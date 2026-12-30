"""The wind and the water on a robot in mjlab (MuJoCo Warp: thousands of environments on a
GPU), as event terms:

    from mjaerohydro import Float, Surface, Water
    from mjaerohydro.mjlab import fluid_events

    cfg.events.update(fluid_events(entity="robot", surfaces=[Surface(site="wing", chord=0.3, span=1.6)],
                                   floats=[Float(geom="hull", density=0.4)], water=Water(0.0)))

NOT RUN AGAINST mjlab: written from mjlab 1.6.0's source, on a machine that cannot run it
(mjlab wants Python 3.11 and, to train, an NVIDIA GPU). What is tried here, in
tests/test_mjlab.py, is MjlabFluids on a stand-in for mjlab's Simulation that holds MuJoCo's
own state as torch tensors: the forces are those of the CPU side. What is not tried is mjlab
itself: the names used of it (sim.data.xpos .., sim.mj_model, env.scene[..], env.step_dt,
EventTermCfg) and that an event of mode "step" is the place for this.

What is different from MujocoFluids, by mjlab's making: an event of mode "step" comes once in an
environment's step (decimation physics steps), not once in a physics step. The forces are
therefore worked out once in an environment's step and held over it. With a step of 0.02 s
that is how often MujocoFluids works out the aerodynamics and the water's resistance anyway; the
buoyancy, which MujocoFluids works out every physics step, is
held as well, which a light body on stiff water may answer by bobbing. A smaller environment
step, or calling MjlabFluids.apply() from where the physics steps are made, is the way out.

The forces are written to xfrc_applied of the bodies they act on, in the place of what was
there: another term that writes the same bodies' xfrc_applied (mjlab's
apply_external_force_torque) and this one take each other's away.
"""
from __future__ import annotations

import numpy as np

from .mujoco import build
from .robot import Settings


def torch_like(torch, value, like):
    """A value as a tensor of the shape, kind and place of another."""
    return torch.zeros_like(like) + torch.as_tensor(value, dtype=like.dtype, device=like.device)


def _matrices(torch, quat):
    """Rotation matrices of quaternions (w x y z): (..., 4) -> (..., 3, 3)."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return torch.stack(rows, -1).reshape(tuple(quat.shape[:-1]) + (3, 3))


def _multiply(torch, a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


class MjlabFluids:
    """One robot's wind and water in every environment of an mjlab Simulation.

    sim: mjlab's Simulation (its mj_model, num_envs, device, and data with xpos, xquat,
    xipos, subtree_com, cvel, time and xfrc_applied as tensors, the environments first).
    surfaces, floats: as MujocoFluids's. prefix: what goes before the names given
    ("robot/" for the entity "robot"). step_dt: the time from one apply() to the next.

    The data is taken as the simulation has it. Where the bodies are and how they move
    should be of the moment (after the simulation's forward()), not what a step left: a
    step old, the forces of a wing in water are no longer sure to hold.
    """

    def __init__(self, sim, surfaces=(), floats=(), prefix="", step_dt=None, settings=None, water=None, wind=(0.0, 0.0, 0.0),
                 current=(0.0, 0.0, 0.0), dtype=None, propellers=()):
        import torch

        from .backend import TorchBackend

        self.torch, self.sim = torch, sim
        self.dtype = dtype or torch.float32
        backend = TorchBackend(device=sim.device, dtype=self.dtype)
        self.fluids, self.notes = build(sim.mj_model, surfaces, floats, prefix, num_envs=sim.num_envs, backend=backend,
                                        settings=settings or Settings(), water=water, wind=wind, current=current, propellers=propellers)
        if step_dt is not None:
            self.fluids.layout.timestep = float(step_dt)
        layout = self.fluids.layout
        touched = sorted(set(layout.surface_anchor.tolist()) | set(layout.float_body.tolist()) | set(layout.propeller_body.tolist()))
        # The propellers with a hinge turn as it does; the others as set_propeller_speed() says.
        self._dof = torch.as_tensor(np.maximum(layout.propeller_dof, 0), dtype=torch.long, device=sim.device)
        self._hinged = torch.as_tensor(layout.propeller_dof >= 0, device=sim.device)
        self._sign = torch.as_tensor(layout.propeller_sign, dtype=self.dtype, device=sim.device)
        self._speed = torch.zeros((sim.num_envs, len(layout.propeller_dof)), dtype=self.dtype, device=sim.device)
        self.bodies = torch.as_tensor(touched, dtype=torch.long, device=sim.device)
        self.body_iquat = torch.as_tensor(sim.mj_model.body_iquat, dtype=self.dtype, device=sim.device)

    def reset(self, env_ids=None):
        self.fluids.reset(env_ids)

    def set_propeller_speed(self, speed):
        """How fast the propellers turn [rad/s], (num_envs, P) or what goes with it: above
        zero pushing along their axes. Stays until set again. (One with a hinge turns as
        its hinge.)"""
        self._speed = torch_like(self.torch, speed, self._speed)

    def wrench(self):
        """(num_envs, nbody, 6): the forces and torques of this step."""
        torch, data = self.torch, self.sim.data
        tensor = lambda x: torch.as_tensor(x, device=self.sim.device).to(self.dtype)
        xquat = tensor(data.xquat)
        if self._speed.shape[1]:
            hinge = self._sign * tensor(data.qvel)[:, self._dof]
            self.fluids.set_propeller_speed(torch.where(self._hinged, hinge, self._speed))
        state = {"xpos": tensor(data.xpos), "xipos": tensor(data.xipos), "subtree_com": tensor(data.subtree_com), "cvel": tensor(data.cvel),
                 "xmat": _matrices(torch, xquat), "ximat": _matrices(torch, _multiply(torch, xquat, self.body_iquat))}
        return self.fluids.wrench(state, tensor(data.time).reshape(-1))

    def apply(self):
        """Works out this step's forces and writes them to xfrc_applied of the bodies they
        act on."""
        if len(self.bodies):
            wrench = self.wrench()
            self.sim.data.xfrc_applied[:, self.bodies] = wrench[:, self.bodies].to(self.sim.data.xfrc_applied.dtype)


class _Terms:
    """The event terms of one robot; the forces are set up when the first of them is called
    (the simulation does not exist before)."""

    def __init__(self, entity, kwargs):
        self.entity, self.kwargs, self.fluids = entity, kwargs, None

    def _ready(self, env):
        if self.fluids is None:
            self.fluids = MjlabFluids(env.sim, prefix=self.entity + "/", step_dt=env.step_dt, **self.kwargs)
            for note in self.fluids.notes:
                print(f"[mjaerohydro] {self.entity}: {note}")
        return self.fluids

    def step(self, env, env_ids):
        del env_ids  # every environment, every step
        self._ready(env).apply()

    def reset(self, env, env_ids):
        self._ready(env).reset(env_ids)


def fluid_events(entity="robot", **kwargs):
    """Event terms for ManagerBasedRlEnvCfg.events: the forces every step, and a fresh start
    of what they remember in the environments that are reset. kwargs: MjlabFluids's (surfaces,
    floats, water, wind, current, settings). The MjlabFluids itself is terms["..."].func.__self__.fluids
    once the environment has stepped, to set its wind, current or water from other terms."""
    from mjlab.managers.event_manager import EventTermCfg

    terms = _Terms(entity, kwargs)
    return {f"{entity}_fluids": EventTermCfg(func=terms.step, mode="step"),
            f"{entity}_fluids_reset": EventTermCfg(func=terms.reset, mode="reset")}
