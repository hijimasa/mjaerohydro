"""The wind and the water on one robot in many environments: from where its bodies are and
how they move to the forces on them, step by step. Nothing in here knows a simulator: the bodies' state comes in as arrays
named as MuJoCo names them, with the environments first, and what comes out is to be added to
xfrc_applied. mujoco.py feeds it from MuJoCo on the CPU, mjlab.py from mjlab.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .aero import AeroSurfaces
from .backend import NumpyBackend
from .buoyancy import FloatingBodies
from .water import WaterSurface


@dataclass
class Layout:
    """What of the model the forces need; see mujoco.layout_from_model()."""

    nbody: int = 0
    timestep: float = 0.002
    gravity: float = 9.81
    body_root: np.ndarray = None  # (nbody,) the body at the root of each body's tree
    # The aerodynamic surfaces, S of them:
    surface_body: np.ndarray = None  # (S,) the body the surface's frame is given in
    surface_pos: np.ndarray = None  # (S, 3) the surface's frame in that body
    surface_rot: np.ndarray = None  # (S, 3, 3)
    surface_anchor: np.ndarray = None  # (S,) the body that moves, which carries the surface's rigid group
    surface_group: np.ndarray = None  # (S, G) the group's bodies, padded with the anchor
    surface_group_mass: np.ndarray = None  # (S, G) their masses, 0 for the padding
    # The floating links, L of them:
    float_body: np.ndarray = None  # (L,)
    float_group: np.ndarray = None  # (L, G) the link and the bodies fixed to it, padded
    float_group_mass: np.ndarray = None  # (L, G)
    float_group_inertia: np.ndarray = None  # (L, G, 3) about the bodies' principal axes


@dataclass
class Settings:
    """How the forces are worked out."""

    aerodynamics_dt: float = 0.02  # [s] how often the forces are worked out; held between
    hydrodynamics_dt: float = 0.02
    water_density: float = 1.0  # against fresh water's


class RobotFluids:
    """wind, current: the air's and the water's own velocity, (3,) or one an environment
    (B, 3). water: a WaterSurface, or None for none. All three may be set at any time."""

    def __init__(self, layout: Layout, surfaces=(), controller_density=1.225, floats=(), num_envs=1, backend=None,
                 settings: Settings | None = None, water: WaterSurface | None = None, wind=(0.0, 0.0, 0.0), current=(0.0, 0.0, 0.0)):
        self.xp = xp = backend or NumpyBackend()
        self.layout, self.settings = layout, settings or Settings()
        self.num_envs = num_envs
        self.water, self.wind, self.current = water, wind, current
        s = self.settings
        self.aero = AeroSurfaces(surfaces, controller_density, num_envs, xp, body_mass=layout.surface_group_mass.sum(-1)) if len(surfaces) else None
        self.floats = FloatingBodies(floats, num_envs, xp) if len(floats) else None
        self.body_root = xp.index(layout.body_root)
        if self.aero:
            self.surface_body, self.surface_anchor = xp.index(layout.surface_body), xp.index(layout.surface_anchor)
            self.surface_group = xp.index(layout.surface_group.reshape(-1))
            self.surface_group_mass = xp.array(layout.surface_group_mass)
            self.surface_pos, self.surface_rot = xp.array(layout.surface_pos), xp.array(layout.surface_rot)
            self.surface_span = xp.array([spec.span for spec in surfaces])
        if self.floats:
            self.float_body = xp.index(layout.float_body)
            self.float_group = xp.index(layout.float_group.reshape(-1))
            self.float_group_mass = xp.array(layout.float_group_mass)
            self.float_group_inertia = xp.array(layout.float_group_inertia)
            self.float_mass = xp.sum(self.float_group_mass, -1)
        self.reset()

    def reset(self, env_ids=None):
        """Start afresh in the environments given, or in all (and then the count of the steps
        as well)."""
        xp, B = self.xp, self.num_envs
        if env_ids is None:
            self.steps = 0
        if self.aero:
            self.aero.reset(env_ids)
            fresh = {"force": xp.zeros((B, self.aero.S, 3)), "torque": xp.zeros((B, self.aero.S, 3)), "arm": xp.zeros((B, self.aero.S, 3))}
            self._held = fresh if env_ids is None or not hasattr(self, "_held") else self._put(self._held, fresh, env_ids)
        if self.floats:
            self.floats.reset(env_ids)
            fresh = {"force": xp.zeros((B, self.floats.L, 3)), "torque": xp.zeros((B, self.floats.L, 3))}
            self._resistance = fresh if env_ids is None or not hasattr(self, "_resistance") else self._put(self._resistance, fresh, env_ids)

    @staticmethod
    def _put(old, fresh, env_ids):
        for key in old:
            old[key][env_ids] = fresh[key][env_ids]
        return old

    def set_flap_angle(self, radians):
        """The flaps of the surfaces [rad], (B, S) or what goes with it."""
        self.aero.set_flap_angle(radians)

    # ---- helpers -------------------------------------------------------------------------

    def _velocity(self, state, bodies, point):
        """How bodies (K,) turn, and how they move at points (B, K, 3) of the world."""
        xp = self.xp
        cvel = state["cvel"][:, bodies]
        turning = cvel[..., 0:3]
        return turning, cvel[..., 3:6] + xp.cross(turning, point - state["subtree_com"][:, self.body_root[bodies]])

    def _group_com(self, state, group, mass, fallback):
        """The centre of mass of rigid groups: group (K * G,), mass (K, G) -> (B, K, 3)."""
        xp = self.xp
        K, G = tuple(mass.shape)
        where = state["xipos"][:, group].reshape((self.num_envs, K, G, 3))
        total = xp.sum(mass, -1)
        com = xp.sum(where * mass[..., None], 2) / xp.where(total > 0.0, total, 1.0)[..., None]
        return xp.where((total > 0.0)[..., None], com, fallback), where

    # ---- the forces ----------------------------------------------------------------------

    def wrench(self, state, time=0.0):
        """What the wind and the water do in this step: (B, nbody, 6), force and then torque
        on each body at its centre of mass, as xfrc_applied has them. To be called once
        before every step of the physics.

        state: xpos, xipos, subtree_com (B, nbody, 3), xmat, ximat (B, nbody, 3, 3) and
        cvel (B, nbody, 6) of mjData, after mj_forward or a step. time: of the simulation
        [s], a number or (B,).
        """
        xp, B = self.xp, self.num_envs
        out = xp.zeros((B, self.layout.nbody, 6))
        time = xp.array(time).reshape((-1, 1))
        with xp.errstate():
            if self.aero:
                self._aerodynamics(state, time, out)
            if self.floats:
                self._buoyancy(state, time, out)
        self.steps += 1
        return out

    def _aerodynamics(self, state, time, out):
        xp, B, lay, s = self.xp, self.num_envs, self.layout, self.settings
        anchor_com = state["xipos"][:, self.surface_anchor]
        anchor_rot = state["ximat"][:, self.surface_anchor]
        every = max(1, int(round(s.aerodynamics_dt / lay.timestep)))
        if self.steps % every == 0:
            body_pos, body_rot = state["xpos"][:, self.surface_body], state["xmat"][:, self.surface_body]
            # How far each surface on "auto" is under water: it is taken to stand span high.
            if self.water is not None:
                level, _ = self.water.at(body_pos, time)
                self.aero.set_submersion((level - (body_pos[..., 2] - 0.5 * self.surface_span)) / self.surface_span)
            else:
                self.aero.set_submersion(0.0)
            position = body_pos + xp.sum(body_rot * self.surface_pos[:, None, :], -1)
            R = body_rot @ self.surface_rot
            relative = position - state["subtree_com"][:, self.body_root[self.surface_body]]
            group_com, _ = self._group_com(state, self.surface_group, self.surface_group_mass, anchor_com)
            arm = group_com - anchor_com
            # The rigid group moves as its centre of mass does; with the turning, the surface
            # as its own place on it does.
            turning, moving = self._velocity(state, self.surface_anchor, group_com)
            moving = moving + xp.cross(turning, position - group_com)
            force, torque = self.aero.step(moving, R[..., 0], R[..., 1], R[..., 2], relative, every * lay.timestep, turning,
                                           self.wind, self.current)
            sound = (xp.isfinite(xp.sum(force, -1)) & xp.isfinite(xp.sum(torque, -1)))[..., None]
            self._held = {"force": xp.where(sound, force, 0.0), "torque": xp.where(sound, torque, 0.0),
                          "arm": xp.sum(anchor_rot * arm[..., None], -2)}  # in the anchor's frame
        # Held from one working out to the next, at the group's centre of mass.
        force = self._held["force"]
        arm = xp.sum(anchor_rot * self._held["arm"][..., None, :], -1)
        xp.add_at(out, self.surface_anchor, xp.stack([force[..., 0], force[..., 1], force[..., 2]] + [
            (self._held["torque"] + xp.cross(arm, force))[..., k] for k in range(3)], -1))

    def _buoyancy(self, state, time, out):
        xp, B, lay, s, floats = self.xp, self.num_envs, self.layout, self.settings, self.floats
        if self.water is None:
            floats.state["in"] = floats.state["in"] & False
            floats.state["reached"] = floats.state["reached"] & False
            return
        L, G = tuple(self.float_group_mass.shape)
        position, R, own = state["xpos"][:, self.float_body], state["xmat"][:, self.float_body], state["xipos"][:, self.float_body]
        inside = floats.in_water(position, R, self.water, time)
        com, where = self._group_com(state, self.float_group, self.float_group_mass, own)
        mass = self.float_mass
        current = xp.zeros((B, 1, 3)) + xp.array(self.current).reshape((-1, 1, 3))
        # Each voxel of the link's shape pushes up as far as it is under water.
        points, forces, submerged = floats.compute(mass, position, R, self.water, time[..., None], 1000.0 * s.water_density, lay.gravity)
        force = xp.sum(forces, 2)
        torque = xp.sum(xp.cross(points - own[:, :, None, :], forces), 2)
        arm = com - own
        turning, moving = self._velocity(state, self.float_body, com)
        # The water's resistance, every hydrodynamics_dt, held between.
        every = max(1, int(round(s.hydrodynamics_dt / lay.timestep)))
        if self.steps % every == 0 and bool(floats.hydrodynamic.any()):
            f, t = floats.hydrodynamics(mass, position, R, com, moving, turning, self.water, time[..., None], every * lay.timestep,
                                        inside, self.wind, self.current)
            fresh = (inside & floats.hydrodynamic)[..., None]
            self._resistance = {"force": xp.where(fresh, f, self._resistance["force"]), "torque": xp.where(fresh, t, self._resistance["torque"])}
        wet = floats.hydrodynamic[..., None]
        force = force + xp.where(wet, self._resistance["force"], 0.0)
        torque = torque + xp.where(wet, self._resistance["torque"] + xp.cross(arm, self._resistance["force"]), 0.0)
        # The link with what is fixed to it is slowed as far as it is under (1 a second all
        # under): against the moving of the group's centre of mass through the water, and
        # against its turning, by the group's inertia about that centre.
        d = floats.damping(submerged)[..., None]
        drag = -d * mass[..., None] * (moving - current)
        rot = state["ximat"][:, self.float_group].reshape((B, L, G, 3, 3))
        spin = turning[:, :, None, :]
        local = xp.sum(rot * spin[..., :, None], -2) * self.float_group_inertia
        r = where - com[:, :, None, :]
        momentum = xp.sum(rot * local[..., None, :], -1) + self.float_group_mass[..., None] * xp.cross(r, xp.cross(spin, r))
        force = force + drag
        torque = torque + xp.cross(arm, drag) - d * xp.sum(momentum, 2)
        live = (inside & (mass > 0.0))[..., None]
        xp.add_at(out, self.float_body, xp.where(live, xp.stack([force[..., k] for k in range(3)] + [torque[..., k] for k in range(3)], -1), 0.0))
