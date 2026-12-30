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
from .propeller import Propellers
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
    surface_group_inertia: np.ndarray = None  # (S, G, 3) about the bodies' principal axes
    surface_fixed: np.ndarray = None  # (S,) whether the group is welded to the world
    # The floating links, L of them:
    float_body: np.ndarray = None  # (L,)
    float_group: np.ndarray = None  # (L, G) the link and the bodies fixed to it, padded
    float_group_mass: np.ndarray = None  # (L, G)
    float_group_inertia: np.ndarray = None  # (L, G, 3) about the bodies' principal axes
    # The propellers, P of them:
    propeller_body: np.ndarray = None  # (P,) the body the propeller is on
    propeller_pos: np.ndarray = None  # (P, 3) its hub in that body
    propeller_axis: np.ndarray = None  # (P, 3) the way it pushes, in that body


@dataclass
class Settings:
    """How the forces are worked out."""

    aerodynamics_dt: float = 0.02  # [s] how often the forces are worked out; held between
    # The forces a surface has in the mean over the time they are held for, the body giving
    # way to them (see RobotFluids._implicit). False: those of the moment, which is 7 times
    # less work and as good in air, but goes wrong in water.
    aerodynamics_implicit: bool = True
    hydrodynamics_dt: float = 0.02
    water_density: float = 1.0  # against fresh water's
    # What may be left out of the water's forces on the floats, to save its time:
    wave_resistance: bool = True  # of the waves a body makes as it goes along: little below a Froude number of 0.15; the most work of all
    wave_making: bool = True  # the waves a body makes heaving, rolling and pitching: without, it bobs and rocks longer
    float_air_drag: bool = True  # the air's pressure on what of a float is above the water: without, the wind does not move it
    # The water's own motion in trains of waves (Wave, sea()): its particles' going round, and the waves' pressure fading with the
    # depth. Without, such waves are a surface that goes up and down, and the water under it stands still.
    wave_motion: bool = True


class RobotFluids:
    """wind, current: the air's and the water's own velocity, (3,) or one an environment
    (B, 3). water: a WaterSurface, or None for none. All three may be set at any time."""

    def __init__(self, layout: Layout, surfaces=(), controller_density=1.225, floats=(), num_envs=1, backend=None,
                 settings: Settings | None = None, water: WaterSurface | None = None, wind=(0.0, 0.0, 0.0), current=(0.0, 0.0, 0.0), propellers=()):
        self.xp = xp = backend or NumpyBackend()
        self.layout, self.settings = layout, settings or Settings()
        self.num_envs = num_envs
        self.water, self.wind, self.current = water, wind, current
        s = self.settings
        self.aero = AeroSurfaces(surfaces, controller_density, num_envs, xp, body_mass=layout.surface_group_mass.sum(-1)) if len(surfaces) else None
        self.floats = FloatingBodies(floats, num_envs, xp) if len(floats) else None
        self.propellers = Propellers(propellers, num_envs, xp, water_density=1000.0 * s.water_density) if len(propellers) else None
        self.body_root = xp.index(layout.body_root)
        if self.propellers:
            self.propeller_body = xp.index(layout.propeller_body)
            self.propeller_pos, self.propeller_axis = xp.array(layout.propeller_pos), xp.array(layout.propeller_axis)
        if self.aero:
            self.surface_body, self.surface_anchor = xp.index(layout.surface_body), xp.index(layout.surface_anchor)
            self.surface_group = xp.index(layout.surface_group.reshape(-1))
            self.surface_group_mass = xp.array(layout.surface_group_mass)
            self.surface_pos, self.surface_rot = xp.array(layout.surface_pos), xp.array(layout.surface_rot)
            self.surface_span = xp.array([spec.span for spec in surfaces])
            anchors = np.asarray(layout.surface_anchor)
            self.surface_same = xp.array((anchors[:, None] == anchors[None, :]).astype(float))  # (S, S) on the same group
            self.surface_leads = xp.bools([int(np.argmax(anchors == a)) == k for k, a in enumerate(anchors)])
            self.implicit = self.settings.aerodynamics_implicit and layout.surface_group_inertia is not None
            self.aero.added_mass_as_inertia = self.implicit
            if self.implicit:
                self.surface_group_inertia = xp.array(layout.surface_group_inertia)
                fixed = np.zeros(len(anchors), dtype=bool) if layout.surface_fixed is None else np.asarray(layout.surface_fixed)
                self.surface_free = xp.bools(list(~fixed & (np.asarray(layout.surface_group_mass).sum(-1) > 0.0)))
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
            fresh = {"force": xp.zeros((B, self.aero.S, 3)), "torque": xp.zeros((B, self.aero.S, 3)), "arm": xp.zeros((B, self.aero.S, 3)),
                     "twist": xp.zeros((B, self.aero.S, 6)), "whole": xp.zeros((B, self.aero.S, 6)),
                     "known": xp.full_bool((B, self.aero.S), False)}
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

    def set_propeller_speed(self, speed):
        """How fast the propellers turn [rad/s], (B, P) or what goes with it: above zero
        pushing along their axes, below zero turned the other way. Stays until set again."""
        self.propellers.set_speed(speed)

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
            if self.propellers:
                self._propellers(state, time, out)
        self.steps += 1
        return out

    def _current_at(self, points, time):
        """The water's own velocity at points (B, K, 3): the current, and in trains of
        waves the water's going round with them."""
        if self.water is None or not self.water.moves or not self.settings.wave_motion:
            return self.current
        xp = self.xp
        return xp.array(self.current).reshape((-1, 1, 3)) + self.water.motion(points, time)[0]

    def _propellers(self, state, time, out):
        xp, body = self.xp, self.propeller_body
        rot = state["xmat"][:, body]
        hub = state["xpos"][:, body] + xp.sum(rot * self.propeller_pos[:, None, :], -1)
        axis = xp.sum(rot * self.propeller_axis[:, None, :], -1)
        _, moving = self._velocity(state, body, hub)
        # (Without water, one on "auto" is in the air; one said to be in water is in water.)
        level = self.water.at(hub, time)[0] if self.water is not None else hub[..., 2] - 1e9
        under = self.propellers.share_under(hub, axis, level)
        force, moment = self.propellers.forces(axis, moving, self.wind, self._current_at(hub, time), under)
        moment = moment + xp.cross(hub - state["xipos"][:, body], force)
        xp.add_at(out, body, xp.stack([force[..., k] for k in range(3)] + [moment[..., k] for k in range(3)], -1))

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
            # The forces go to the rigid group the surface is on, at its centre of mass.
            group_com, where = self._group_com(state, self.surface_group, self.surface_group_mass, anchor_com)
            relative = position - group_com
            arm = group_com - anchor_com
            # The rigid group moves as its centre of mass does; with the turning, the surface
            # as its own place on it does.
            turning, centre = self._velocity(state, self.surface_anchor, group_com)
            moving = centre + xp.cross(turning, position - group_com)
            held_for = every * lay.timestep

            current = self._current_at(position, time)

            def forces(moving, turning):
                return self.aero.step(moving, R[..., 0], R[..., 1], R[..., 2], relative, held_for, turning, self.wind, current)

            before = dict(self.aero.state)
            force, torque = forces(moving, turning)
            twist = xp.stack([centre[..., k] for k in range(3)] + [turning[..., k] for k in range(3)], -1)
            whole, known = self._held["whole"], self._held["known"]
            if self.implicit:
                force, torque, whole = self._implicit(state, forces, before, force, torque, moving, turning, twist, relative, group_com,
                                                      where, held_for)
                known = known | True
            sound = (xp.isfinite(xp.sum(force, -1)) & xp.isfinite(xp.sum(torque, -1)))[..., None]
            self._held = {"force": xp.where(sound, force, 0.0), "torque": xp.where(sound, torque, 0.0),
                          "arm": xp.sum(anchor_rot * arm[..., None], -2),  # in the anchor's frame
                          "twist": twist, "whole": whole, "known": known}
        # Held from one working out to the next, at the group's centre of mass.
        force = self._held["force"]
        arm = xp.sum(anchor_rot * self._held["arm"][..., None, :], -1)
        xp.add_at(out, self.surface_anchor, xp.stack([force[..., 0], force[..., 1], force[..., 2]] + [
            (self._held["torque"] + xp.cross(arm, force))[..., k] for k in range(3)], -1))

    def _implicit(self, state, forces, before, force, torque, moving, turning, twist, relative, group_com, where, held_for):
        """The forces of the surfaces as they are in the mean over the time they are held
        for, with the body giving way to them: (B, S, 3) force and torque, those of a rigid
        group together on its first surface, and that wrench (B, S, 6) for the next time.

        A wing's forces go with the flow it meets, and that flow with how the body moves. In
        air a body hardly changes its motion in a step. In water it does - a wing of 0.5 m2
        at 20 m/s is slowed by its own forces within a millisecond - and forces held as they
        were at the start of a step throw the body back and forth, further each time. So how
        the forces change with the body's motion is found (by working them out again with
        the motion a little different, along and about each axis), and the wrench W on each
        rigid group worked out with the change of motion it brings about itself, v' the
        change of the group's motion since the forces were worked out:

            M v'' = W0 + K v' + F     K: how W changes with the group's motion, M: its inertia

        and what is held is the mean of W0 + K v' over the time.

        M has the fluid in it that the surfaces take along when they speed up (the added
        mass), and the wrench the force with which that fluid holds back, -Ma v''.

        F is all else that acts on the group - its weight, the joints, the ground. It is
        taken as it was over the time before, from how the group's motion changed then under
        the wrench held then: F = Mbody dv / dt - W(before). So a body in balance (a glider on its
        path, a hydrofoil carrying a boat) gets just the forces of the moment, W = W0. The
        first time, with nothing before, F is taken to be the group's weight.
        """
        xp, B = self.xp, self.num_envs
        S, G = tuple(self.surface_group_mass.shape)
        after, carried = self.aero.state, self.aero.added_mass_parts
        six = lambda f, t: xp.stack([f[..., 0], f[..., 1], f[..., 2], t[..., 0], t[..., 1], t[..., 2]], -1)
        base = six(force, torque)
        columns = {"moving": [], "turning": []}
        for what, value in (("moving", moving), ("turning", turning)):
            step = 1e-3 * (1.0 + xp.sqrt(xp.sum(value * value, -1)))[..., None]  # (B, S, 1)
            for k in range(3):
                axis = xp.array([float(k == 0), float(k == 1), float(k == 2)])
                self.aero.state = dict(before)  # (from where the surfaces were: this is no step of theirs)
                f, t = forces(moving + step * axis, turning) if what == "moving" else forces(moving, turning + step * axis)
                columns[what].append((six(f, t) - base) / step)
        self.aero.state = after
        by_moving, by_turning = xp.stack(columns["moving"], -1), xp.stack(columns["turning"], -1)  # (B, S, 6, 3)
        # The surface moves with the group's centre of mass and, by its turning, about it.
        lever = [xp.cross(xp.array([float(k == 0), float(k == 1), float(k == 2)]), relative) for k in range(3)]
        by_turning = by_turning + by_moving @ xp.stack(lever, -1)
        change = xp.stack([by_moving[..., k] for k in range(3)] + [by_turning[..., k] for k in range(3)], -1)  # (B, S, 6, 6)
        sound = xp.isfinite(xp.sum(xp.sum(change, -1), -1)) & xp.isfinite(xp.sum(base, -1))
        change = xp.where(sound[..., None, None], change, 0.0)
        base = xp.where(sound[..., None], base, 0.0)
        # The fluid the surfaces take along: each element's, square to the surface where it
        # acts, as inertia of the group (the group's motion to the element's along its normal
        # is j, and the inertia the sum of m j j').
        along = xp.zeros((B, S, 6, 6))
        if carried is not None:
            m, point, normal = carried
            normal = normal[:, :, None, :] + xp.zeros((B, S, 1, 3))
            turn = xp.cross(point, normal)
            j = xp.stack([normal[..., 0], normal[..., 1], normal[..., 2], turn[..., 0], turn[..., 1], turn[..., 2]], -1)  # (B, S, E, 6)
            along = xp.sum(m[..., None, None] * (j[..., :, None] * j[..., None, :]), 2)
        # The surfaces of a group together.
        change = (self.surface_same @ change.reshape((B, S, 36))).reshape((B, S, 6, 6))
        along = (self.surface_same @ along.reshape((B, S, 36))).reshape((B, S, 6, 6))
        base = self.surface_same @ base
        # The group's own inertia about its centre of mass, in the world.
        mass = self.surface_group_mass
        rot = state["ximat"][:, self.surface_group].reshape((B, S, G, 3, 3))
        turned = xp.stack([rot[..., 0, :], rot[..., 1, :], rot[..., 2, :]], -1)
        d = where - group_com[:, :, None, :]
        eye, one = xp.array(np.eye(3)), xp.array(np.eye(6))
        own = xp.zeros((B, S, 6, 6))
        own[..., :3, :3] = eye * xp.sum(mass, -1)[..., None, None]
        own[..., 3:, 3:] = xp.sum((rot * self.surface_group_inertia[..., None, :]) @ turned
                                  + mass[..., None, None] * (xp.sum(d * d, -1)[..., None, None] * eye - d[..., :, None] * d[..., None, :]), 2)
        # (Before the first mj_forward the bodies have no attitude yet, and so no inertia.)
        free = self.surface_free & (xp.sum(xp.sum(rot[:, :, 0] * rot[:, :, 0], -1), -1) > 0.5)
        # In the measure of the inertia M of the body and the fluid it takes along
        # (y = M^-1/2 W) how the forces change is one matrix A = dt M^-1/2 K M^-1/2 without
        # units, and its even part says what the forces do to the motion's energy: where they
        # take it (the values below 0) they are the ones that cannot be held, and where they
        # give it (a wing past its stall, whose lift falls as it meets the flow more steeply)
        # they are kept as those of the moment - the motion they would bring about within the
        # time is not to be had from how they change now.
        flip = lambda a: xp.stack([a[..., k, :] for k in range(6)], -1)
        values, vectors = xp.eigh(xp.where(free[..., None, None], own + along, one))
        values = xp.maximum(values, 1e-12)
        root = (vectors * (values ** -0.5)[..., None, :]) @ flip(vectors)  # M^-1/2
        back = (vectors * (values ** 0.5)[..., None, :]) @ flip(vectors)  # M^1/2
        A = held_for * (root @ change @ root)
        even, odd = 0.5 * (A + flip(A)), 0.5 * (A - flip(A))
        values, vectors = xp.eigh(even)
        A = (vectors * xp.minimum(values, 0.0)[..., None, :]) @ flip(vectors) + odd
        # All else that acts on the group, from how its motion changed under the last wrench.
        gained = (twist - self._held["twist"])[..., None]
        others = (own @ gained) / held_for - self._held["whole"][..., None]
        weight = xp.zeros((B, S, 6, 1))
        weight[..., 2, 0] = -self.layout.gravity * xp.sum(mass, -1)
        others = xp.where(self._held["known"][..., None, None], others, weight)
        # With the forces changing as A says, the group's motion goes d' = g + A d / dt from
        # d = 0, g being all the forces of the moment; what is held is their mean over the
        # time, (e^A - 1) A^-1 g, less the others. For that function of A: 1 + A / 2 + A^2 / 6
        # where A is small, -1 / A where it is large (the body comes to rest in the fluid
        # within the time, and no further), which is (1 - 2 A / 3 + A^2 / 6)^-1 (1 - A / 6).
        pushed = root @ others
        y = xp.solve(one - A * (2.0 / 3.0) + (A @ A) / 6.0, ((one - A / 6.0) @ (root @ base[..., None] + pushed))[..., 0])[..., None]
        # The fluid taken along holds back as the group speeds up, with the mean of that.
        wrench = (back @ (y - pushed) - along @ (root @ y))[..., 0]
        wrench = xp.where(free[..., None], wrench, base)
        wrench = xp.where(xp.isfinite(xp.sum(wrench, -1))[..., None], wrench, base)
        first = xp.where(self.surface_leads[..., None], wrench, 0.0)
        return first[..., 0:3], first[..., 3:6], wrench

    def _buoyancy(self, state, time, out):
        xp, B, lay, s, floats = self.xp, self.num_envs, self.layout, self.settings, self.floats
        if self.water is None:
            floats.state["in"] = floats.state["in"] & False
            floats.state["reached"] = floats.state["reached"] & False
            return
        L, G = tuple(self.float_group_mass.shape)
        position, R, own = state["xpos"][:, self.float_body], state["xmat"][:, self.float_body], state["xipos"][:, self.float_body]
        wet = floats.wetting(position, R, self.water, time[..., None], s.wave_motion)  # where the shapes are and how far under, once for all below
        inside = floats.in_water(position, R, self.water, time, wet)
        com, where = self._group_com(state, self.float_group, self.float_group_mass, own)
        mass = self.float_mass
        current = xp.zeros((B, 1, 3)) + xp.array(self.current).reshape((-1, 1, 3))
        # The water's pressure on the shape's skin, as far as it is under water.
        force, torque, submerged = floats.buoyancy(mass, position, R, self.water, time[..., None], 1000.0 * s.water_density, lay.gravity, own,
                                                   s.wave_motion)
        arm = com - own
        turning, moving = self._velocity(state, self.float_body, com)
        # (What else acts on the body, as far as it is known here: its weight and the buoyancy.)
        lifted = torque - xp.cross(arm, force)
        known = xp.stack([force[..., 0], force[..., 1], force[..., 2] - lay.gravity * (mass + xp.zeros((B, L))),
                          lifted[..., 0], lifted[..., 1], lifted[..., 2]], -1)
        # The water's friction (on 'hydrodynamic' floats) and the resistance of the waves a
        # body makes as it goes along, every hydrodynamics_dt, held between.
        every = max(1, int(round(s.hydrodynamics_dt / lay.timestep)))
        if self.steps % every == 0:
            f, t = position * 0.0, position * 0.0
            if s.wave_resistance:
                f, t = floats.wave_resistance(position, R, com, moving, self.water, time[..., None], inside, 1000.0 * s.water_density,
                                              lay.gravity, self.current, wet=wet)
            if bool(floats.hydrodynamic.any()):
                rub = floats.friction(position, R, com, moving, turning, self.water, time[..., None], inside, 1000.0 * s.water_density, self.current,
                                      wet)
                f, t = f + rub[0], t + rub[1]
            fresh = inside[..., None]
            self._resistance = {"force": xp.where(fresh, f, self._resistance["force"]), "torque": xp.where(fresh, t, self._resistance["torque"])}
        force = force + self._resistance["force"]
        torque = torque + self._resistance["torque"] + xp.cross(arm, self._resistance["force"])
        # The water's pressure on the shape's faces, the water it takes along, and the air above.
        rot = state["ximat"][:, self.float_group].reshape((B, L, G, 3, 3))
        turned = xp.stack([rot[..., 0, :], rot[..., 1, :], rot[..., 2, :]], -1)
        r = where - com[:, :, None, :]
        eye = xp.array(np.eye(3))
        inertia = xp.sum((rot * self.float_group_inertia[..., None, :]) @ turned
                         + self.float_group_mass[..., None, None] * (xp.sum(r * r, -1)[..., None, None] * eye - r[..., :, None] * r[..., None, :]), 2)
        drag, turn = floats.resistance(mass, inertia, position, R, com, moving, turning, self.water, time[..., None], lay.timestep,
                                       1000.0 * s.water_density, self.current, known, self.wind, lay.gravity, wet, s.wave_making, s.float_air_drag)
        force = force + drag
        torque = torque + xp.cross(arm, drag) + turn
        live = (inside & (mass > 0.0))[..., None]
        xp.add_at(out, self.float_body, xp.where(live, xp.stack([force[..., k] for k in range(3)] + [torque[..., k] for k in range(3)], -1), 0.0))
