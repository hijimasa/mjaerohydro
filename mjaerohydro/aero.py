"""Aerodynamic surfaces: lift, drag and stall after Khan and Nahon 2015, blade elements
along the span, induced velocity models and unsteady effects (see NOTICE for where the model comes from), for
any number of environments at once.

Every array has the environments first and the robot's surfaces second: (B, S, ...). The
blade elements come third, padded to the largest number of them. What the C++ does
surface by surface with ifs is done here with masks; the numbers are the same (the tests
compare with a C++ implementation of the same, step by step). Not from there: the lift is
square to the flow, and a wing in elements is a lifting line (lifting_line() below), which
the tests compare with the theory.

Vectors are in the world's frame (z up). A surface's own frame: x ahead (the chord), y to the left (the span), z up (its normal).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .backend import NumpyBackend

DEG = math.pi / 180.0
# AeroSurface's limits, as its inspector has them by default.
MAX_MOMENT_AOA = 90.0 * DEG
POST_STALL_MOMENT_SCALE = 0.2
POST_STALL_FORCE_SCALE = 0.2
MAX_CL = 2.5
MAX_CD = 2.5
MAX_CL_RATE = 5.0  # a second
MAX_CD_RATE = 5.0
# AerodynamicsController's.
MAX_SURFACE_SPEED = 100.0
VERTICAL_FORCE_FILTER_TIME = 0.1
ANGULAR_VELOCITY_FILTER_TIME = 0.1
MAX_ANGULAR_SPEED = 10.0
MAX_DOWNWASH = 0.5  # of the speed across the span: what a lifting line may turn the flow by
TIP_INSET = 0.15  # of an element's width: see lifting_line()
WAKE_TIME = 0.15  # [s] in which the downwash of a "simple wake" follows the lifting line

AIR, WATER, AUTO = 0, 1, 2  # <fluid_medium>
NONE, PRANDTL, MOMENTUM, SIMPLE_WAKE = 0, 1, 2, 3  # <induced_velocity_model>


@dataclass
class SurfaceSpec:
    """An aerodynamic surface (AeroSurfaceParameters' defaults). Its frame has x ahead (the
    chord), y to the left (the span) and z up (its normal), and is that of the site, geom
    or body named - one of the three - shifted and turned by origin_xyz and origin_quat."""

    site: str = ""
    geom: str = ""
    body: str = ""
    origin_xyz: tuple = (0.0, 0.0, 0.0)  # in the frame named
    origin_quat: tuple = (1.0, 0.0, 0.0, 0.0)  # w x y z
    chord: float = 1.0
    span: float = 1.0
    auto_aspect_ratio: bool = True
    aspect_ratio: float = 1.0
    lift_slope: float = 6.28
    zero_lift_aoa: float = 0.0  # [deg]
    stall_angle_high_air: float = 15.0
    stall_angle_low_air: float = -15.0
    stall_angle_high_water: float = 12.0
    stall_angle_low_water: float = -12.0
    skin_friction_air: float = 0.02
    skin_friction_water: float = 0.01
    flap_fraction: float = 0.0
    max_flap_angle: float = 50.0  # [deg]
    fluid_medium: int = AUTO
    air_density: float = 1.225
    water_density: float = 1027.0
    num_elements: int = 1
    induced_velocity_model: int = PRANDTL
    max_induced_velocity_iterations: int = 5
    induced_velocity_tolerance: float = 0.01
    induced_velocity_relaxation: float = 0.7
    taper_ratio: float = 1.0
    twist_root: float = 0.0  # [deg]
    twist_tip: float = 0.0
    enable_unsteady_effects: bool = False
    enable_added_mass: bool = True
    added_mass_coefficient: float = 0.75
    enable_wagner_lag: bool = True
    wagner_time_constant: float = 4.0

    def effective_aspect_ratio(self) -> float:
        return self.span / self.chord if self.auto_aspect_ratio else self.aspect_ratio

    def legacy_fluid_density(self) -> float:
        return self.water_density if self.fluid_medium == WATER else self.air_density


def lifting_line(position, width, chord, lift_slope):
    """Prandtl's lifting line in horseshoe vortices, one an element: the bound vortex across
    the element, a trailing vortex from each of its ends. position, width, chord: of the
    elements along the span [m]; lift_slope: of the section [1/rad].

    Returns (downwash, solve), two (E, E) arrays: downwash @ circulation is the downwash
    [m/s] at each element's middle (positive under a wing that lifts; an element is in the
    downwash of its own vortices and in the upwash of the others'), and solve is the inverse
    of 1 + (chord * lift_slope / 2) * downwash, which takes what is missing of the
    circulations to what has to be added to them (exactly so below the stall).
    """
    y, b, c = (np.asarray(v, dtype=float) for v in (position, width, chord))
    low, high = y - 0.5 * b, y + 0.5 * b
    # The two outermost vortices are a little inside the tips. With vortices at the very tips,
    # six elements of a rectangular wing lift 4 % more and have 9 % less induced drag than a
    # thousand; with them 0.15 of an element's width inside, 2 % more and 1 % less (and the
    # thousand the same).
    low[0], high[-1] = low[0] + TIP_INSET * b[0], high[-1] - TIP_INSET * b[-1]
    downwash = (1.0 / (y[:, None] - low[None, :]) - 1.0 / (y[:, None] - high[None, :])) / (4.0 * math.pi)
    solve = np.linalg.inv(np.eye(len(y)) + (0.5 * c * lift_slope)[:, None] * downwash)
    return downwash, solve


class AeroSurfaces:
    """The surfaces of one robot in num_envs environments: AeroSurface and what
    AerodynamicsController does around it (SurfaceDriver in the C++).

    controller_density: the density the robot's <aerodynamics> gives (1.225 without one).
    """

    def __init__(self, specs, controller_density=1.225, num_envs=1, backend=None):
        self.specs = list(specs)
        self.xp = xp = backend or NumpyBackend()
        self.num_envs = B = num_envs
        self.S = S = len(self.specs)
        self.E = E = max([max(s.num_elements, 1) for s in self.specs] + [1])

        def per(fn):
            return xp.array([float(fn(s)) for s in self.specs])

        self.chord, self.span = per(lambda s: s.chord), per(lambda s: s.span)
        self.ar = per(lambda s: s.effective_aspect_ratio())
        self.lift_slope = per(lambda s: s.lift_slope)
        self.zero_lift = per(lambda s: s.zero_lift_aoa * DEG)
        self.stall_high_air, self.stall_low_air = per(lambda s: s.stall_angle_high_air * DEG), per(lambda s: s.stall_angle_low_air * DEG)
        self.stall_high_water, self.stall_low_water = per(lambda s: s.stall_angle_high_water * DEG), per(lambda s: s.stall_angle_low_water * DEG)
        self.friction_air, self.friction_water = per(lambda s: s.skin_friction_air), per(lambda s: s.skin_friction_water)
        self.flap_fraction = per(lambda s: s.flap_fraction)
        self.max_flap = per(lambda s: s.max_flap_angle * DEG)
        self.air_density, self.water_density = per(lambda s: s.air_density), per(lambda s: s.water_density)
        self.relaxation = per(lambda s: s.induced_velocity_relaxation)
        self.tolerance = per(lambda s: s.induced_velocity_tolerance)
        self.added_mass_coefficient = per(lambda s: s.added_mass_coefficient)
        self.wagner_time_constant = per(lambda s: s.wagner_time_constant)
        self.is_auto = xp.bools([s.fluid_medium == AUTO for s in self.specs])
        self.says_water = xp.bools([s.fluid_medium == WATER for s in self.specs])
        self.blade = xp.bools([s.num_elements > 1 for s in self.specs])
        self.model = [s.induced_velocity_model for s in self.specs]
        self.is_model = {m: xp.bools([s.induced_velocity_model == m for s in self.specs]) for m in (NONE, PRANDTL, MOMENTUM, SIMPLE_WAKE)}
        self.max_iterations = xp.array([1.0 if s.induced_velocity_model == NONE else float(s.max_induced_velocity_iterations) for s in self.specs])
        self.iterations = max([1 if s.induced_velocity_model == NONE else s.max_induced_velocity_iterations for s in self.specs if s.num_elements > 1] + [0])
        self.wagner = xp.bools([s.enable_unsteady_effects and s.enable_wagner_lag for s in self.specs])
        self.added_mass = xp.bools([s.enable_unsteady_effects and s.enable_added_mass for s in self.specs])

        # AeroSurface.InitializeBladeElements, padded: (S, E).
        frac, pos, chord, twist, espan, valid = [], [], [], [], [], []
        for s in self.specs:
            n = max(s.num_elements, 1)
            row = [[], [], [], [], [], []]
            for i in range(E):
                f = (i + 0.5) / n
                fm = abs(2.0 * (f - 0.5))
                row[0].append(f)
                row[1].append((f - 0.5) * s.span)
                row[2].append(s.chord * (1.0 - (1.0 - s.taper_ratio) * fm))
                row[3].append((s.twist_root + (s.twist_tip - s.twist_root) * min(max(fm, 0.0), 1.0)) * DEG)
                row[4].append(s.span / n)
                row[5].append(i < n and s.num_elements > 1)
            for acc, r in zip((frac, pos, chord, twist, espan, valid), row):
                acc.append(r)
        self.e_frac, self.e_pos, self.e_chord, self.e_twist, self.e_span = (xp.array(a) for a in (frac, pos, chord, twist, espan))
        self.e_area = self.e_chord * self.e_span
        self.e_valid = xp.bools(valid)
        self.e_count = xp.array([float(max(s.num_elements, 1)) for s in self.specs])
        # Wings (PRANDTL, SIMPLE_WAKE): the lifting line of each, padded with elements of no effect.
        self.lifting = self.is_model[PRANDTL] | self.is_model[SIMPLE_WAKE]
        downwash, solve = np.zeros((S, E, E)), np.zeros((S, E, E)) + np.eye(E)
        for k, s in enumerate(self.specs):
            n = s.num_elements
            if n > 1 and s.induced_velocity_model in (PRANDTL, SIMPLE_WAKE):
                downwash[k, :n, :n], solve[k, :n, :n] = lifting_line(pos[k][:n], espan[k][:n], chord[k][:n], s.lift_slope)
        self.ll_downwash, self.ll_solve = xp.array(downwash), xp.array(solve)

        # The medium each surface is taken to be in (see the C++ Surface's constructor).
        water0, density0 = [], []
        for s in self.specs:
            if s.fluid_medium == AUTO:
                water0.append(False), density0.append(s.air_density)
            elif controller_density <= 0.0:
                water0.append(s.fluid_medium == WATER), density0.append(s.water_density if s.fluid_medium == WATER else s.air_density)
            else:
                water0.append(abs(controller_density - s.water_density) < abs(controller_density - s.air_density)), density0.append(controller_density)
        ones = xp.zeros((B, S)) + 1.0
        self.water = xp.bools(water0) & xp.full_bool((B, S), True)
        self.density = ones * xp.array(density0)
        self.submersion = xp.zeros((B, S))
        self.flap = xp.zeros((B, S))
        self.reset()

    # ---- state ---------------------------------------------------------------------------

    def reset(self, env_ids=None):
        """Forget what the surfaces remember (filters, the coefficients of the step before,
        the wakes) in the environments given, or in all."""
        xp, B, S, E = self.xp, self.num_envs, self.S, self.E
        fresh = {
            "qs_cl": xp.zeros((B, S)), "qs_cd": xp.zeros((B, S)), "qs_init": xp.full_bool((B, S), False),
            "e_velocity": xp.zeros((B, S, E, 3)), "e_aoa": xp.zeros((B, S, E)), "e_cl": xp.zeros((B, S, E)), "e_cd": xp.zeros((B, S, E)),
            "e_prev_velocity": xp.zeros((B, S, E, 3)), "e_prev_cl": xp.zeros((B, S, E)), "e_prev_cd": xp.zeros((B, S, E)),
            "e_prev_init": xp.full_bool((B, S, E), False), "e_lag": xp.zeros((B, S, E)), "e_tip_loss": xp.zeros((B, S, E)) + 1.0,
            "wake_induced": xp.zeros((B, S, E, 3)),
            "f_angular": xp.zeros((B, S, 3)), "has_angular": xp.full_bool((B, S), False),
            "f_vertical": xp.zeros((B, S)), "has_vertical": xp.full_bool((B, S), False),
        }
        if env_ids is None or not hasattr(self, "state"):
            self.state = fresh
        else:
            for key, value in fresh.items():
                self.state[key][env_ids] = value[env_ids]

    def set_submersion(self, ratio):
        """For the surfaces on "auto": how much of each is under water, (B, S), 0 to 1. All
        under, a surface is in water; partly, its density lies between the two."""
        xp = self.xp
        r = xp.clip(xp.array(ratio) + xp.zeros((self.num_envs, self.S)), 0.0, 1.0)
        density = xp.where(r >= 1.0, self.water_density, xp.where(r <= 0.0, self.air_density, self.air_density + (self.water_density - self.air_density) * r))
        self.submersion = xp.where(self.is_auto, r, self.submersion)
        self.water = xp.where(self.is_auto, r >= 1.0, self.water)
        self.density = xp.where(self.is_auto, density, self.density)

    def set_flap_angle(self, radians):
        xp = self.xp
        self.flap = xp.clip(xp.array(radians) + xp.zeros((self.num_envs, self.S)), -self.max_flap, self.max_flap)

    def ambient(self, wind, current):
        """The fluid's own velocity where each surface is: the current in water, the wind in
        air, between the two for a surface on "auto" that is partly under. (B, S, 3)."""
        xp = self.xp
        zero = xp.zeros((self.num_envs, self.S, 3))
        wind = zero + xp.array(wind).reshape((-1, 1, 3))
        current = zero + xp.array(current).reshape((-1, 1, 3))
        sub = self.submersion[..., None]
        auto = xp.where(sub >= 1.0, current, xp.where(sub <= 0.0, wind, wind + (current - wind) * sub))
        return xp.where(self.is_auto[..., None], auto, xp.where(self.says_water[..., None], current, wind))

    # ---- coefficients --------------------------------------------------------------------

    def _lerp(self, a, b, t):
        return a + (b - a) * self.xp.clip(t, 0.0, 1.0)

    def _derive(self):
        """The lift slope of the finite wing, and the zero lift and stall angles as the flap
        moves them: (B, S) each."""
        xp, flap = self.xp, self.flap
        cls = self.lift_slope * self.ar / (self.ar + 2.0 * (self.ar + 4.0) / (self.ar + 2.0)) + xp.zeros((self.num_envs, self.S))
        stall_high = xp.where(self.water, self.stall_high_water, self.stall_high_air)
        stall_low = xp.where(self.water, self.stall_low_water, self.stall_low_air)
        flat = xp.abs(cls) < 1e-12  # without a lift slope the angles stay where they are
        safe = xp.where(flat, 1.0, cls)
        theta = xp.acos(xp.clip(2.0 * self.flap_fraction - 1.0, -1.0, 1.0))
        effectiveness = 1.0 - (theta - xp.sin(theta)) / math.pi
        correction = self._lerp(0.8, 0.4, (xp.abs(flap) / DEG - 10.0) / 50.0)
        delta = cls * effectiveness * correction * flap
        fraction = xp.clip(1.0 - 0.5 * (self.flap_fraction - 0.1) / 0.3, 0.0, 1.0)
        zero = self.zero_lift - delta / safe
        high = zero + (cls * (stall_high - self.zero_lift) + delta * fraction) / safe
        low = zero + (cls * (stall_low - self.zero_lift) + delta * fraction) / safe
        return {
            "slope": cls,
            "zero": xp.where(flat, self.zero_lift + cls * 0.0, zero),
            "high": xp.where(flat, stall_high, high),
            "low": xp.where(flat, stall_low, low),
        }

    def _post_stall_scale(self, aoa, high, low, scale):
        xp = self.xp
        start = xp.maximum(xp.abs(xp.where(aoa >= 0.0, high, low)), 0.0)
        end = xp.maximum(start, math.pi * 0.5)
        value = self._lerp(1.0, scale, (xp.abs(aoa) - start) / xp.maximum(end - start, 1e-4))
        return xp.where(xp.abs(aoa) <= start, 1.0, value)

    def _coefficients(self, aoa, slope, d, skip_induced_drag, extra=()):
        """Lift, drag and moment coefficients at an angle of attack: the flight below the
        stall, the stall, and between the two over some degrees. 'extra' are the trailing
        axes of aoa beyond (B, S) (the blade elements)."""
        xp = self.xp

        def up(x):  # (B, S) or (S,) -> broadcast over the trailing axes
            x = x + xp.zeros((self.num_envs, self.S))
            return x.reshape(tuple(x.shape) + (1,) * len(extra)) if extra else x

        zero, high, low, ar, flap = up(d["zero"]), up(d["high"]), up(d["low"]), up(self.ar), up(self.flap)
        friction = up(xp.where(self.water, self.friction_water, self.friction_air))
        pad_high = DEG * self._lerp(15.0, 5.0, (xp.abs(flap) / DEG + 50.0) / 100.0)
        pad_low = DEG * self._lerp(15.0, 5.0, (-xp.abs(flap) / DEG + 50.0) / 100.0)
        padded_high, padded_low = high + pad_high, low - pad_low

        def proportion(angle):
            angle = xp.clip(angle, -MAX_MOMENT_AOA, MAX_MOMENT_AOA)
            return 0.25 - 0.175 * (1.0 - 2.0 * xp.abs(angle) / math.pi)

        # Below the stall.
        lift = slope * (aoa - zero)
        if skip_induced_drag:
            off = xp.abs(aoa - zero)
            low_c = (lift, friction + 0.01 * off * off, -lift * 0.25)
        else:
            induced = xp.where(ar > 0.01, lift / (math.pi * ar), 0.0)
            eff = aoa - zero - induced
            tangential = friction * xp.cos(eff)
            normal = (lift + xp.sin(eff) * tangential) / xp.cos(eff)
            low_c = (lift, normal * xp.sin(eff) + tangential * xp.cos(eff), -normal * proportion(eff))
        # Stalled: the flow has come off, the surface is a flat plate.
        lift_at_stall = slope * (xp.where(aoa > high, high, low) - zero)
        induced = xp.where(ar > 0.01, lift_at_stall / (math.pi * ar), 0.0)
        room = math.pi / 2.0 - xp.abs(xp.where(aoa > 0.0, high, low))
        fade = xp.where(xp.abs(room) < 1e-12, 0.0, xp.clip((math.pi / 2.0 - xp.clip(xp.abs(aoa), 0.0, math.pi / 2.0)) / xp.where(xp.abs(room) < 1e-12, 1.0, room), 0.0, 1.0))
        eff = aoa - zero - induced * fade
        normal = (1.98 - 4.26e-2 * flap * flap + 2.1e-1 * flap) * xp.sin(eff) * (
            1.0 / (0.56 + 0.44 * xp.abs(xp.sin(eff))) - 0.41 * (1.0 - xp.exp(-17.0 / xp.maximum(ar, 0.1))))
        tangential = 0.5 * friction * xp.cos(eff)
        stall_c = (normal * xp.cos(eff) - tangential * xp.sin(eff), normal * xp.sin(eff) + tangential * xp.cos(eff),
                   -normal * proportion(eff) * self._post_stall_scale(aoa, high, low, POST_STALL_MOMENT_SCALE))
        in_low = (aoa < high) & (aoa > low)
        full = (aoa > padded_high) | (aoa < padded_low)
        t = xp.clip(xp.where(aoa > high, (aoa - high) / (padded_high - high), (low - aoa) / (low - padded_low)), 0.0, 1.0)
        return tuple(xp.where(in_low, a, xp.where(full, b, a + (b - a) * t)) for a, b in zip(low_c, stall_c))

    def coefficients(self, angle_of_attack, skip_induced_drag=False):
        """Lift, drag and moment coefficients of every surface at an angle [rad], before the
        fade after the stall and the limits: three arrays (B, S)."""
        with self.xp.errstate():
            d = self._derive()
            return self._coefficients(self.xp.array(angle_of_attack) + self.xp.zeros((self.num_envs, self.S)), d["slope"], d, skip_induced_drag)

    # ---- forces --------------------------------------------------------------------------

    def _pitching_moment(self, forward, left, size):
        return left * (-size)[..., None]  # about the span

    def _local(self, v, forward, left, up):
        """A world vector in the surface's frame, as (right, up, ahead)."""
        xp = self.xp
        return -xp.sum(v * left, -1), xp.sum(v * up, -1), xp.sum(v * forward, -1)

    def _quasi_steady(self, fluid, forward, left, up, relative, dt, d):
        """One element: the flow in the plane of the chord and the normal."""
        xp, st = self.xp, self.state
        _, ly, lz = self._local(fluid, forward, left, up)
        speed2 = ly * ly + lz * lz
        active = (speed2 >= 0.0001) & ~self.blade
        speed = xp.sqrt(xp.where(active, speed2, 1.0))
        aoa = xp.atan2(ly, -lz)
        cl, cd, cm = self._coefficients(aoa, d["slope"], d, False)
        scale = self._post_stall_scale(aoa, d["high"], d["low"], POST_STALL_FORCE_SCALE)
        cl = xp.clip(cl * scale, -MAX_CL, MAX_CL)
        cd = xp.clip(cd * scale, 0.0, MAX_CD)
        cl = xp.where(st["qs_init"], xp.clip(cl, st["qs_cl"] - MAX_CL_RATE * dt, st["qs_cl"] + MAX_CL_RATE * dt), cl)
        cd = xp.where(st["qs_init"], xp.clip(cd, st["qs_cd"] - MAX_CD_RATE * dt, st["qs_cd"] + MAX_CD_RATE * dt), cd)
        st["qs_cl"] = xp.where(active, cl, st["qs_cl"])
        st["qs_cd"] = xp.where(active, cd, st["qs_cd"])
        st["qs_init"] = st["qs_init"] | active
        q = 0.5 * self.density * speed2
        area = self.chord * self.span
        drag_dir = up * (ly / speed)[..., None] + forward * (lz / speed)[..., None]
        # The lift square to the flow (across the span), on the side of the surface's normal.
        side = xp.where(lz <= 0.0, 1.0, -1.0)
        lift_dir = (forward * (ly / speed)[..., None] - up * (lz / speed)[..., None]) * side[..., None]
        force = lift_dir * (cl * q * area)[..., None] + drag_dir * (cd * q * area)[..., None]
        torque = self._pitching_moment(forward, left, cm * q * area * self.chord) + xp.cross(relative, force)
        mask = active[..., None]
        return xp.where(mask, force, 0.0), xp.where(mask, torque, 0.0), aoa, cl, cd

    def _induced(self, cl, velocity):
        """The momentum model (rotors): the induced velocity (its y, the only part there is)
        and the tip loss of each element. Nothing, and no loss, for the other models."""
        xp = self.xp
        valid = self.e_valid
        vy, vz = velocity[..., 1], velocity[..., 2]
        zeros = xp.zeros(tuple(cl.shape))
        out_y, out_f = zeros, zeros + 1.0
        if bool(self.is_model[MOMENTUM].any()):
            density = self.air_density[..., None]  # the C# has only air here
            v2 = xp.sum(velocity * velocity, -1)
            thrust = xp.sum(xp.where(valid, xp.abs(cl * 0.5 * density * v2 * self.e_area), 0.0), -1)
            axial = xp.sum(xp.where(valid, vy, 0.0), -1) / self.e_count
            disk = xp.maximum(math.pi * self.span * self.span / 4.0, 0.01)
            hover = xp.sqrt(xp.maximum(thrust, 0.001) / (2.0 * self.air_density * disk))
            climb = -axial
            mu = climb / (2.0 * hover)
            ratio = -climb / hover
            under = (climb / 2.0) ** 2 - hover * hover
            descent = xp.where(ratio < 1.5, hover * (1.0 + 0.5 * ratio),
                               xp.where(ratio < 2.0, hover * (2.5 - 0.5 * ratio),
                                        xp.where(under > 0.0, -climb / 2.0 - xp.sqrt(xp.maximum(under, 0.0)), hover * 0.5)))
            v_i = xp.where(xp.abs(climb) < 0.1 * hover, hover, xp.where(climb > 0.0, hover * (xp.sqrt(1.0 + mu * mu) - mu), descent))
            v_i = xp.clip(v_i, 0.01, hover * 3.0)[..., None]
            r = xp.clip(self.e_frac, 0.01, 0.99)
            phi = xp.atan2(xp.abs(vy + v_i), xp.abs(vz) + 0.1)
            f_tip = (1.0 - r) / (r * xp.maximum(xp.sin(phi), 0.05))  # two blades
            F = xp.clip((2.0 / math.pi) * xp.acos(xp.clip(xp.exp(-f_tip), -1.0, 1.0)), 0.05, 1.0)
            m = self.is_model[MOMENTUM][..., None]
            out_y, out_f = xp.where(m, -v_i / xp.sqrt(F), out_y), xp.where(m, F, out_f)
        return xp.stack([zeros, out_y, zeros], -1), out_f

    def _blade_elements(self, fluid, forward, left, up, relative, dt, angular, d):
        """The surface in elements along its span."""
        xp, st = self.xp, self.state
        B, S, E = self.num_envs, self.S, self.E
        valid = self.e_valid & self.blade[..., None]  # (S, E)
        f3 = lambda x: x[:, :, None, :]  # (B, S, 3) -> (B, S, 1, 3)
        # Each element meets the flow of the middle of the surface, less what its own place on
        # the turning link moves by.
        offset = f3(left) * self.e_pos[..., None]
        flow = f3(fluid) - xp.cross(f3(angular), offset)
        lx, ly, lz = self._local(flow, f3(forward), f3(left), f3(up))
        velocity = xp.stack([lx, ly, lz], -1)
        moving = (xp.sum(velocity * velocity, -1) >= 0.0001) & valid
        st["e_velocity"] = xp.where(valid[..., None], velocity, st["e_velocity"])
        # A wing's lifting line works with the section's lift slope (what the wing's span does
        # to it is the downwash, found below); the others with the finite wing's.
        slope = xp.where(self.lifting, self.lift_slope, d["slope"])[..., None]
        high, low = d["high"][..., None], d["low"][..., None]
        lifting = self.lifting[..., None]  # (S, 1)
        in_plane = xp.sqrt(velocity[..., 1] ** 2 + velocity[..., 2] ** 2)  # the speed across the span

        # The induced velocities, found by going round until they settle.
        induced = xp.zeros((B, S, E, 3))
        circulation = xp.zeros((B, S, E))
        converged = xp.full_bool((B, S), False)
        tip_loss = st["e_tip_loss"]
        zeros = xp.zeros((B, S, E))
        for iteration in range(self.iterations):
            going = (iteration < self.max_iterations) & ~converged & self.blade  # (B, S)
            previous = induced
            effective = velocity + induced
            aoa = xp.atan2(effective[..., 1], -effective[..., 2]) + self.e_twist
            cl, cd, _ = self._coefficients(aoa, slope, d, True, extra=(E,))
            scale = self._post_stall_scale(aoa, high, low, POST_STALL_FORCE_SCALE)
            now = moving & going[..., None]
            st["e_aoa"] = xp.where(now, aoa, st["e_aoa"])
            st["e_cl"] = xp.where(now, cl * scale, st["e_cl"])
            st["e_cd"] = xp.where(now, cd * scale, st["e_cd"])
            g = going[..., None]
            # Rotors: the momentum model, taken part of the way.
            fresh, loss = self._induced(st["e_cl"], velocity)
            tip_loss = xp.where(g & valid, loss, tip_loss)
            relaxed = previous + (fresh - previous) * self.relaxation[..., None, None]
            # Wings: each element's circulation is 1/2 V c cl in the downwash of them all. What
            # is missing of it is put right for all the elements together.
            missing = xp.where(moving & lifting, 0.5 * in_plane * self.e_chord * st["e_cl"], 0.0) - circulation
            step = (self.ll_solve @ missing[..., None])[..., 0] * self.relaxation[..., None]
            circulation = xp.where(g & valid & lifting, circulation + step, circulation)
            wash = (self.ll_downwash @ circulation[..., None])[..., 0]
            wash = xp.clip(wash, -MAX_DOWNWASH * in_plane, MAX_DOWNWASH * in_plane)
            line = xp.stack([zeros, -wash, zeros], -1)
            fresh = xp.where(lifting[..., None], line, fresh)
            relaxed = xp.where(lifting[..., None], line, relaxed)
            change = xp.sqrt(xp.sum((fresh - previous) ** 2, -1))
            size = xp.sqrt(xp.sum(fresh * fresh, -1))
            max_change = xp.amax(xp.where(valid, change, 0.0), -1)
            max_size = xp.amax(xp.where(valid, size, 0.0), -1)
            done = xp.where(max_size > 0.001, max_change / xp.where(max_size > 0.001, max_size, 1.0) < self.tolerance, max_change < 0.0001)
            induced = xp.where((g & valid)[..., None], relaxed, induced)
            converged = xp.where(going, done, converged)
        st["e_tip_loss"] = tip_loss
        if bool(self.is_model[SIMPLE_WAKE].any()):
            # The wake takes its time: the downwash follows what the lifting line says.
            wake = (self.is_model[SIMPLE_WAKE][..., None] & valid)[..., None]
            developed = st["wake_induced"] + (induced - st["wake_induced"]) * (1.0 - math.exp(-dt / WAKE_TIME) if dt > 0.0 else 0.0)
            st["wake_induced"] = xp.where(wake, developed, st["wake_induced"])
            induced = xp.where(wake, developed, induced)

        # The forces.
        effective = velocity + induced
        aoa = xp.atan2(effective[..., 1], -effective[..., 2]) + self.e_twist
        cl, cd, cm = self._coefficients(aoa, slope * tip_loss, d, True, extra=(E,))
        V = xp.sqrt(xp.sum(velocity * velocity, -1))
        if bool(self.wagner.any()):
            # The circulation lags behind the angle of attack.
            lagging = moving & self.wagner[..., None] & (V >= 0.1) & (self.e_chord >= 0.001)
            safe_v = xp.where(V >= 0.1, V, 1.0)
            tau = xp.maximum(self.wagner_time_constant[..., None] * self.e_chord / safe_v, dt)
            gamma = 0.5 * self.lift_slope[..., None] * st["e_aoa"] * V * self.e_chord
            lag = self._lerp(st["e_lag"], gamma, dt / (tau + dt))
            factor = xp.where(xp.abs(gamma) > 0.001, xp.clip(lag / xp.where(xp.abs(gamma) > 0.001, gamma, 1.0), 0.1, 1.5), 1.0)
            st["e_lag"] = xp.where(lagging, lag, st["e_lag"])
            cl = cl * xp.where(lagging, factor, 1.0)
        scale = self._post_stall_scale(aoa, high, low, POST_STALL_FORCE_SCALE)
        cl = xp.clip(cl * scale, -MAX_CL, MAX_CL)
        cd = xp.clip(cd * scale, 0.0, MAX_CD)
        limited = st["e_prev_init"]
        cl = xp.where(limited, xp.clip(cl, st["e_prev_cl"] - MAX_CL_RATE * dt, st["e_prev_cl"] + MAX_CL_RATE * dt), cl)
        cd = xp.where(limited, xp.clip(cd, st["e_prev_cd"] - MAX_CD_RATE * dt, st["e_prev_cd"] + MAX_CD_RATE * dt), cd)
        st["e_cl"] = xp.where(moving, cl, st["e_cl"])
        st["e_cd"] = xp.where(moving, cd, st["e_cd"])
        # The drag along the flow the element meets, its own downwash with it (the world's x
        # when there is next to none); the lift square to that flow across the span, on the side
        # of the surface's normal. So the downwash of a wing turns some of its lift into drag:
        # the induced drag.
        met = f3(up) * effective[..., 1:2] + f3(forward) * effective[..., 2:3] - f3(left) * effective[..., 0:1]
        met2 = xp.sum(effective * effective, -1)
        x_axis = xp.array([1.0, 0.0, 0.0])
        drag_dir = xp.where((met2 < 0.0001)[..., None], x_axis, met / xp.sqrt(xp.where(met2 < 0.0001, 1.0, met2))[..., None])
        across = xp.sqrt(effective[..., 1] ** 2 + effective[..., 2] ** 2)
        safe = xp.where(across < 0.01, 1.0, across)
        side = xp.where(effective[..., 2] <= 0.0, 1.0, -1.0)
        lift_dir = (f3(forward) * (effective[..., 1] / safe)[..., None] - f3(up) * (effective[..., 2] / safe)[..., None]) * side[..., None]
        lift_dir = xp.where((across < 0.01)[..., None], f3(up) + lift_dir * 0.0, lift_dir)
        q = 0.5 * self.density[..., None] * met2
        force = lift_dir * (cl * q * self.e_area)[..., None] + drag_dir * (cd * q * self.e_area)[..., None]
        if bool(self.added_mass.any()) and dt > 0.0:
            # A force against a change of the flow. The C# adds it, which it has in the
            # surface's frame, to the others in the world's as it is.
            added = self.density[..., None] * math.pi * self.e_chord * self.e_chord / 4.0 * self.e_span * self.added_mass_coefficient[..., None]
            f = (velocity - st["e_prev_velocity"]) * (-added / dt)[..., None]
            f = xp.where(xp.isfinite(f[..., 0])[..., None], f, 0.0)
            limit = self.density[..., None] * xp.sum(velocity * velocity, -1) * self.e_area * 10.0
            size = xp.sqrt(xp.sum(f * f, -1))
            f = xp.where((size > limit)[..., None], f * (limit / xp.where(size > 0.0, size, 1.0))[..., None], f)
            f = xp.stack([f[..., 2], -f[..., 0], f[..., 1]], -1)
            force = force + xp.where(self.added_mass[..., None, None], f, 0.0)
        arm = f3(relative) + offset
        moment = xp.cross(arm, force)
        pitch = cm * q * self.e_area * self.e_chord
        pitching = f3(left) * (-pitch)[..., None]  # about the span
        m = moving[..., None]
        total_force = xp.sum(xp.where(m, force, 0.0), 2)
        total_torque = xp.sum(xp.where(m, moment + pitching, 0.0), 2)
        st["e_prev_velocity"] = xp.where(valid[..., None], velocity, st["e_prev_velocity"])
        st["e_prev_cl"] = xp.where(valid, st["e_cl"], st["e_prev_cl"])
        st["e_prev_cd"] = xp.where(valid, st["e_cd"], st["e_prev_cd"])
        st["e_prev_init"] = st["e_prev_init"] | (valid & xp.full_bool((B, S, E), True))
        return total_force, total_torque

    def calculate(self, fluid_velocity, forward, left, up, relative_position, dt, angular_velocity=None):
        """The force and the torque of every surface in a flow: AeroSurface.CalculateForces.

        fluid_velocity: of the fluid against the middle of each surface, in the world.
        relative_position: of each surface from the robot's centre of mass; the torque is
        about that centre. angular_velocity: of the surface's link. All (B, S, 3).
        """
        xp = self.xp
        with xp.errstate():
            d = self._derive()
            if angular_velocity is None:
                angular_velocity = xp.zeros((self.num_envs, self.S, 3))
            force, torque, _, _, _ = self._quasi_steady(fluid_velocity, forward, left, up, relative_position, dt, d)
            if bool(self.blade.any()):
                bf, bt = self._blade_elements(fluid_velocity, forward, left, up, relative_position, dt, angular_velocity, d)
                blade = self.blade[..., None]
                force, torque = xp.where(blade, bf, force), xp.where(blade, bt, torque)
            return force, torque

    def step(self, velocity, forward, left, up, relative_position, dt, angular_velocity=None, wind=(0.0, 0.0, 0.0),
             current=(0.0, 0.0, 0.0)):
        """What AerodynamicsController does in a step of its physics (0.02 s there): the
        the forces worked out twice and averaged, the
        vertical force smoothed.

        velocity: of each surface's link where the surface is. wind, current: the air's and
        the water's own velocity, (3,) or (B, 3). Returns force and torque, (B, S, 3) each.
        """
        xp, st = self.xp, self.state
        if angular_velocity is None:
            angular_velocity = xp.zeros((self.num_envs, self.S, 3))
        ambient = self.ambient(wind, current)

        def limited(v, top):
            speed = xp.sqrt(xp.sum(v * v, -1))
            return xp.where((speed > top)[..., None], v * (top / xp.where(speed > top, speed, 1.0))[..., None], v)

        turning = limited(angular_velocity, MAX_ANGULAR_SPEED)
        turning = xp.where(st["has_angular"][..., None], st["f_angular"] + (turning - st["f_angular"]) * (dt / (ANGULAR_VELOCITY_FILTER_TIME + dt)), turning)
        st["f_angular"], st["has_angular"] = turning, st["has_angular"] | True
        flow = ambient - limited(velocity, MAX_SURFACE_SPEED)
        # The surface is asked twice a step, and its own state moves on twice.
        force1, torque1 = self.calculate(flow, forward, left, up, relative_position, dt, turning)
        force2, torque2 = self.calculate(flow, forward, left, up, relative_position, dt, turning)
        force, torque = 0.5 * (force1 + force2), 0.5 * (torque1 + torque2)
        fz = xp.where(st["has_vertical"], st["f_vertical"] + (force[..., 2] - st["f_vertical"]) * (dt / (VERTICAL_FORCE_FILTER_TIME + dt)), force[..., 2])
        st["f_vertical"], st["has_vertical"] = fz, st["has_vertical"] | True
        force = xp.stack([force[..., 0], force[..., 1], fz], -1)
        return force, torque
