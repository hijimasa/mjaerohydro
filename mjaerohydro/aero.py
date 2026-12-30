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
MAX_CL = 2.5
MAX_CD = 2.5
# AerodynamicsController's.
MAX_DOWNWASH = 0.5  # of the speed across the span: what a lifting line may turn the flow by
STALL_PASSES = 3  # see _blade_elements()
TIP_INSET = 0.15  # of an element's width: see lifting_line()
WAKE_TIME = 0.15  # [s] in which the downwash of a "simple wake" follows the lifting line
# Where along the span a surface in one piece is looked at (in spans from the middle, to
# the left), and the share of the area each place stands for: Gauss's three of each half.
_G = 0.5 * math.sqrt(0.6)
SPAN_PLACES = tuple(0.25 * (side * (1.0 + g)) for side in (-1.0, 1.0) for g in ((_G * 2.0), 0.0, -(_G * 2.0)))
SPAN_SHARES = tuple(0.5 * w for _ in (0, 1) for w in (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0))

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
    added_mass_coefficient: float = 1.0  # of a thin plate's, rho pi (chord / 2)^2 a metre of span
    enable_wagner_lag: bool = True
    wagner_time_constant: float = 4.0

    def effective_aspect_ratio(self) -> float:
        """span^2 / area. (A wing in elements may narrow towards its tips: its area is that
        of its mean chord. A rotor's blade, MOMENTUM, is taken by its chord at the root.)"""
        if not self.auto_aspect_ratio:
            return self.aspect_ratio
        narrows = self.num_elements > 1 and self.induced_velocity_model != MOMENTUM
        return self.span / (self.chord * (0.5 * (1.0 + self.taper_ratio) if narrows else 1.0))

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


def uneven_share(span, chord, lift_slope, wing_slope, elements=60):
    """How much of a difference of the angle of attack along the span a wing in one piece is
    to feel, for its lift to be the lifting line's. The slope of the finite wing is for the
    same angle all along; with more on the one half and less on the other (a wing that
    rolls) each half is in the other's upwash and its own downwash, and less of the
    difference is left: 0.70 of it at an aspect ratio of 5.3, 0.76 at 10."""
    if span <= 0.0 or chord <= 0.0 or abs(wing_slope) < 1e-12:
        return 1.0
    width = np.full(elements, span / elements)
    y = (np.arange(elements) + 0.5) * span / elements - 0.5 * span
    _, solve = lifting_line(y, width, np.full(elements, chord), lift_slope)
    line = float(np.sum((solve @ (0.5 * chord * lift_slope * y)) * y))
    strips = float(np.sum(0.5 * chord * wing_slope * y * y))
    return min(max(line / strips, 0.0), 1.0)


def span_loading(span, chord, lift_slope, elements=60):
    """How the lift of a wing in level flight is spread along its span, at SPAN_PLACES, as
    the lifting line has it: more in the middle, less towards the tips (1.14 to 0.74 of the
    mean at an aspect ratio of 5.3). The six sum to 1 with SPAN_SHARES."""
    places, shares = np.array(SPAN_PLACES), np.array(SPAN_SHARES)
    if span <= 0.0 or chord <= 0.0:
        return np.ones(len(places))
    width = np.full(elements, span / elements)
    y = (np.arange(elements) + 0.5) * span / elements - 0.5 * span
    _, solve = lifting_line(y, width, np.full(elements, chord), lift_slope)
    at = np.interp(places * span, y, solve @ np.ones(elements))
    return at / float(np.sum(at * shares))


def elements_of_a_finite_wing(position, width, chord, twist, span, lift_slope, wing_slope):
    """For a wing in elements without induced velocities, what the lifting line would do to
    it: how the lift is spread over the elements (they have the slope of the finite wing, which
    is for the wing as a whole), the share of a difference along the span that is felt, and
    the twist that is felt - the angle each element would have to be set at, with the wing's
    slope and that spread, to carry what it carries on the lifting line by the wing's twist
    (a twist that is the same all along is felt as it is; of washout towards the tips, less at
    the tips and some of it in the middle). position, width, chord, twist [rad]: of the
    elements, (E,). Returns ((E,) which keeps the wing's lift in level flight what it is, the
    share, (E,))."""
    y, b, c, t = (np.asarray(v, dtype=float) for v in (position, width, chord, twist))
    if span <= 0.0 or len(y) < 2 or float(np.min(c)) <= 0.0 or abs(wing_slope) < 1e-12:
        return np.ones(len(y)), 1.0, t
    fine = max(60, 2 * len(y))
    at = (np.arange(fine) + 0.5) * span / fine - 0.5 * span
    chord_at = np.interp(at, y, c)  # (as the elements have it; even beyond the outermost's middle)
    _, solve = lifting_line(at, np.full(fine, span / fine), chord_at, lift_slope)
    level = solve @ (0.5 * chord_at * lift_slope)  # the circulations a radian of angle of attack
    loading = np.interp(y, at, level / chord_at)
    loading = loading * float(np.sum(c * b)) / float(np.sum(loading * c * b))
    line = float(np.sum((solve @ (0.5 * chord_at * lift_slope * at)) * at) * span / fine)
    strips = float(np.sum(0.5 * c * wing_slope * loading * y * y * b))
    felt = np.interp(y, at, (solve @ (0.5 * chord_at * lift_slope * np.interp(at, y, t))) / level)
    return loading, line / strips, felt


class AeroSurfaces:
    """The surfaces of one robot in num_envs environments: AeroSurface and what
    AerodynamicsController does around it (SurfaceDriver in the C++).

    controller_density: the density the robot's <aerodynamics> gives (1.225 without one).
    """

    def __init__(self, specs, controller_density=1.225, num_envs=1, backend=None, body_mass=None):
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
        # A wing in one piece: how its lift is spread along the span, and how much of a
        # difference along the span it feels - with that spread, for the wing to be held
        # against rolling as the lifting line holds it.
        loading = np.array([span_loading(s.span, s.chord, s.lift_slope) for s in self.specs])
        even = float(np.sum(np.array(SPAN_SHARES) * np.array(SPAN_PLACES) ** 2))
        self.loading = xp.array(loading)
        self.uneven = per(lambda s: uneven_share(s.span, s.chord, s.lift_slope, s.lift_slope * s.effective_aspect_ratio() / (
            s.effective_aspect_ratio() + 2.0 * (s.effective_aspect_ratio() + 4.0) / (s.effective_aspect_ratio() + 2.0)))) * xp.array(
            even / np.sum(np.array(SPAN_SHARES) * loading * np.array(SPAN_PLACES) ** 2, -1))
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
        # [kg] of what each surface is on, (S,): see the added mass in _blade_elements(). None: heavy.
        # True: the fluid the surfaces take along is left to who asks, as mass to be added to
        # the body's (added_mass_parts: each element's mass (B, S, E), where it acts from the
        # centre the torques are about (B, S, E, 3), and the normal it acts along (B, S, 3)),
        # and no force of it is given here.
        self.added_mass_as_inertia = False
        self.added_mass_parts = None
        self.body_mass = None if body_mass is None else xp.array(np.asarray(body_mass, dtype=float))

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
        # A wing in elements without induced velocities is a finite wing all the same.
        e_loading, e_uneven, e_felt = np.ones((S, E)), np.ones(S), np.array(twist, dtype=float)
        for k, sp in enumerate(self.specs):
            n = sp.num_elements
            if n > 1 and sp.induced_velocity_model == NONE:
                ar = sp.effective_aspect_ratio()
                e_loading[k, :n], e_uneven[k], e_felt[k, :n] = elements_of_a_finite_wing(
                    pos[k][:n], espan[k][:n], chord[k][:n], twist[k][:n], sp.span, sp.lift_slope,
                    sp.lift_slope * ar / (ar + 2.0 * (ar + 4.0) / (ar + 2.0)))
        self.e_loading, self.e_uneven, self.e_twist_felt = xp.array(e_loading), xp.array(e_uneven), xp.array(e_felt)
        self.plain = xp.bools([sp.num_elements > 1 and sp.induced_velocity_model == NONE for sp in self.specs])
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
        """Forget what the surfaces remember (the flow of the step before, the lag of the
        circulation, the wakes) in the environments given, or in all."""
        xp, B, S, E = self.xp, self.num_envs, self.S, self.E
        fresh = {
            "e_velocity": xp.zeros((B, S, E, 3)), "e_aoa": xp.zeros((B, S, E)), "e_cl": xp.zeros((B, S, E)), "e_cd": xp.zeros((B, S, E)),
            "am_normal": xp.zeros((B, S, E)), "am_has": xp.full_bool((B, S, E), False), "am_force": xp.zeros((B, S, E)),
            "e_lag": xp.zeros((B, S, E)), "e_tip_loss": xp.zeros((B, S, E)) + 1.0,
            "wake_induced": xp.zeros((B, S, E, 3)),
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
        spread = lambda u: zero + (u if len(tuple(getattr(u, "shape", ()))) == 3 else xp.array(u).reshape((-1, 1, 3)))  # (B, S, 3) as it is
        wind, current = spread(wind), spread(current)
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
        # A thin aerofoil's lift is at the quarter of its chord, and with it comes a moment
        # that does not change with the angle: of the camber, which is known here by the angle
        # of no lift alone (pi/2 times it, as for a camber line that is a parabola: -0.057 for
        # -2.08 degrees, where a NACA 2412 has -0.053), and of the flap (thin aerofoil theory's
        # -1/2 sin(theta) (1 - cos(theta)) a radian, less by what the flap does less than the
        # theory says, as for its lift).
        moment = 0.5 * math.pi * self.zero_lift - 0.5 * xp.sin(theta) * (1.0 - xp.cos(theta)) * correction * flap
        return {
            "moment": moment + xp.zeros((self.num_envs, self.S)),
            "slope": cls,
            "zero": xp.where(flat, self.zero_lift + cls * 0.0, zero),
            "high": xp.where(flat, stall_high, high),
            "low": xp.where(flat, stall_low, low),
        }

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
            low_c = (lift, friction + 0.01 * off * off, up(d["moment"]) + lift * 0.0)
        else:
            induced = xp.where(ar > 0.01, lift / (math.pi * ar), 0.0)
            eff = aoa - zero - induced
            tangential = friction * xp.cos(eff)
            normal = (lift + xp.sin(eff) * tangential) / xp.cos(eff)
            # (The plate's force a little behind the quarter of the chord, and the moment of
            # the camber and the flap, which a wing has with no lift as well.)
            low_c = (lift, normal * xp.sin(eff) + tangential * xp.cos(eff), up(d["moment"]) - normal * proportion(eff))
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
                   -normal * proportion(eff))
        in_low = (aoa < high) & (aoa > low)
        full = (aoa > padded_high) | (aoa < padded_low)
        t = xp.clip(xp.where(aoa > high, (aoa - high) / (padded_high - high), (low - aoa) / (low - padded_low)), 0.0, 1.0)
        stalled = xp.where(in_low, 0.0, xp.where(full, 1.0, t))  # 0 flying, 1 with the flow all off
        return tuple(xp.where(in_low, a, xp.where(full, b, a + (b - a) * t)) for a, b in zip(low_c, stall_c)) + (stalled,)

    def coefficients(self, angle_of_attack, skip_induced_drag=False):
        """Lift, drag and moment coefficients of every surface at an angle [rad], before the
        limits: three arrays (B, S)."""
        with self.xp.errstate():
            d = self._derive()
            return self._coefficients(self.xp.array(angle_of_attack) + self.xp.zeros((self.num_envs, self.S)), d["slope"], d, skip_induced_drag)[:3]

    # ---- forces --------------------------------------------------------------------------

    def _pitching_moment(self, forward, left, size):
        return left * (-size)[..., None]  # about the span

    def _met_while_pitching(self, ly, lz, rate, chord, d, slope, skip_induced_drag, extra, twist=0.0):
        """The flow along the normal that sets the angle of attack of a section that turns
        about the span at 'rate' [rad/s, nose down]: ly is that flow at the surface's origin,
        a quarter of the chord behind the leading edge; s behind it the flow is ly - s rate.

        With the flow on, a thin aerofoil's circulation is that of the flow at three quarters
        of the chord (thin aerofoil theory: a wing that pitches up lifts more while it does).
        With the flow off there is no such place, and the plate has the flow of its middle.
        """
        xp = self.xp
        middle = ly - 0.25 * chord * rate
        stalled = self._coefficients(xp.atan2(middle, -lz) + twist, slope, d, skip_induced_drag, extra=extra)[3]
        return ly - (0.5 - 0.25 * stalled) * chord * rate

    def _held_against_pitching(self, ly, lz, rate, chord, width, density, stalled):
        """What holds a section of 'width' against turning about the span, besides the lift of
        the flow it meets: a force along the normal at three quarters of the chord, another
        at the middle of the chord, and a torque about the span (to the left).

        With the flow on: thin aerofoil theory's force without circulation that goes with the
        rate, rho pi (c/2)^2 U rate, at three quarters of the chord; about the quarter of the
        chord that is the pi/8 rho U c^3 rate of the books. With the flow off: each place
        along the chord is pushed by the flow across it, 1/2 rho cd w |w|, w = the flow along
        the normal there; summed over the chord, less what the plate has of it already with
        the flow of its middle everywhere. A plate turning about its middle in still fluid is
        held with rho cd rate^2 c^4 / 64 a metre of span.
        """
        xp = self.xp
        force = (1.0 - stalled) * density * math.pi * chord * chord / 4.0 * width * rate * lz
        middle = ly - 0.25 * chord * rate
        cd = 1.98 * (1.0 - 0.41 * (1.0 - xp.exp(-17.0 / xp.maximum(self.ar, 0.1))))
        across, torque = -middle * xp.abs(middle), 0.0
        for place, share in zip(SPAN_PLACES, SPAN_SHARES):  # (the same six places, along the chord)
            behind = place * chord
            w = middle - behind * rate
            across = across + share * w * xp.abs(w)
            torque = torque + share * behind * w * xp.abs(w)
        off = stalled * 0.5 * density * cd[..., None] * width * chord
        return force, off * across, off * torque

    def _local(self, v, forward, left, up):
        """A world vector in the surface's frame, as (right, up, ahead)."""
        xp = self.xp
        return -xp.sum(v * left, -1), xp.sum(v * up, -1), xp.sum(v * forward, -1)

    def _quasi_steady(self, fluid, forward, left, up, relative, dt, d, angular=None):
        """A surface in one piece: the flow in the plane of the chord and the normal.

        A surface that turns meets another flow at each place along its span: rolling, more
        from below on the one side and from above on the other, which is what holds a wing
        against rolling; turning about its normal, faster on the one side. So the forces are
        summed over the span, at three places of each half (Gauss's, which sum a flow that
        changes evenly along the half as the whole of it would), each with the flow it meets
        and where it is. A surface that does not turn has the forces of its middle.

        Below the stall the wing's own downwash evens out part of such a difference along the
        span (uneven_share): of the lift, which goes with the speed times the angle from the
        line of no lift. With the flow off there is none, and each place has its own flow.
        """
        xp = self.xp
        f3 = lambda x: x[:, :, None, :]  # (B, S, 3) -> (B, S, 1, 3)
        along = xp.array(SPAN_PLACES) * self.span[..., None]  # (S, N) to the left of the middle
        out = f3(left) * along[..., None]  # (B, S, N, 3)
        flow = f3(fluid) + xp.zeros(tuple(out.shape))
        if angular is not None:
            flow = flow - xp.cross(f3(angular), out)
        ly, lz = xp.sum(flow * f3(up), -1), xp.sum(flow * f3(forward), -1)
        origin_y, rate, chord = ly, 0.0, self.chord[..., None]
        if angular is not None:
            rate = xp.sum(angular * left, -1)[..., None]  # about the span, to the left: nose down
            stalled = self._coefficients(xp.atan2(ly - 0.25 * chord * rate, -lz), d["slope"][..., None], d, False, extra=(1,))[3]
            share = self.uneven[..., None] + (1.0 - self.uneven[..., None]) * stalled
            # What is evened out is what the lift goes with: the flow across the line of no
            # lift, speed times the angle from that line. So also the difference of the speed
            # along the span of a wing that turns about its normal, as far as it lifts.
            lean = (xp.sin(d["zero"]) / xp.cos(d["zero"]))[..., None]
            middle = xp.sum(fluid * up, -1)[..., None] + xp.sum(fluid * forward, -1)[..., None] * lean
            ly = middle + (ly + lz * lean - middle) * share - lz * lean
            ly = ly + (self._met_while_pitching(origin_y, lz, rate, chord, d, d["slope"][..., None], False, (1,)) - origin_y)
        speed2 = ly * ly + lz * lz
        active = (speed2 >= 0.0001) & ~self.blade[..., None]
        speed = xp.sqrt(xp.where(active, speed2, 1.0))
        aoa = xp.atan2(ly, -lz)
        cl, cd, cm, flow_off = self._coefficients(aoa, d["slope"][..., None], d, False, extra=(1,))
        cl = xp.clip(cl, -MAX_CL, MAX_CL)
        cd = xp.clip(cd, 0.0, MAX_CD)
        # With the flow on, the lift is spread along the span as the lifting line spreads it:
        # less towards the tips. With the flow off, each place has what it meets.
        area = (self.chord * self.span)[..., None] * xp.array(SPAN_SHARES) * (self.loading + (1.0 - self.loading) * flow_off)
        q = 0.5 * self.density[..., None] * speed2 * area
        drag_dir = f3(up) * (ly / speed)[..., None] + f3(forward) * (lz / speed)[..., None]
        # The lift square to the flow (across the span), on the side of the surface's normal.
        side = xp.where(lz <= 0.0, 1.0, -1.0)
        lift_dir = (f3(forward) * (ly / speed)[..., None] - f3(up) * (lz / speed)[..., None]) * side[..., None]
        force = lift_dir * (cl * q)[..., None] + drag_dir * (cd * q)[..., None]
        torque = f3(left) * (-(cm * q * self.chord[..., None]))[..., None] + xp.cross(f3(relative) + out, force)
        mask = active[..., None]
        force, torque = xp.sum(xp.where(mask, force, 0.0), 2), xp.sum(xp.where(mask, torque, 0.0), 2)
        if angular is not None:
            push, across, turn = self._held_against_pitching(origin_y, lz, rate, chord, self.span[..., None] * xp.array(SPAN_SHARES),
                                                             self.density[..., None], flow_off)
            there = ~self.blade[..., None, None]
            push, across = xp.where(there, f3(up) * push[..., None], 0.0), xp.where(there, f3(up) * across[..., None], 0.0)
            force = force + xp.sum(push + across, 2)
            torque = torque + xp.sum(xp.cross(f3(relative) + out - f3(forward) * (0.5 * chord)[..., None], push)
                                     + xp.cross(f3(relative) + out - f3(forward) * (0.25 * chord)[..., None], across)
                                     + xp.where(there, f3(left) * turn[..., None], 0.0), 2)
        middle = len(SPAN_PLACES) // 2
        return force, torque, aoa[..., middle], cl[..., middle], cd[..., middle]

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
        origin_y = ly
        rate = xp.sum(angular * left, -1)[..., None]  # about the span, to the left: nose down
        section = xp.where(self.lifting, self.lift_slope, d["slope"])[..., None]
        plain = self.plain[..., None]  # (S, 1): a finite wing without induced velocities
        twist_now = self.e_twist + xp.zeros((B, 1, 1))
        if bool(self.plain.any()):
            # As for a wing in one piece (_quasi_steady): of a difference along the span of
            # what the lift goes with, only the share is felt that the downwash leaves.
            off = self._coefficients(xp.atan2(ly - 0.25 * self.e_chord * rate, -lz) + self.e_twist, section, d, True, extra=(E,))[3]
            share = self.e_uneven[..., None] + (1.0 - self.e_uneven[..., None]) * off
            lean = (xp.sin(d["zero"]) / xp.cos(d["zero"]))[..., None]
            middle = xp.sum(fluid * up, -1)[..., None] + xp.sum(fluid * forward, -1)[..., None] * lean
            ly = xp.where(plain, middle + (ly + lz * lean - middle) * share - lz * lean, ly)
            # And of the wing's twist what the lifting line leaves; all of it with the flow off.
            twist_now = xp.where(plain, self.e_twist_felt + (self.e_twist - self.e_twist_felt) * off, twist_now)
        ly = ly + (self._met_while_pitching(origin_y, lz, rate, self.e_chord, d, section, True, (E,), self.e_twist) - origin_y)
        velocity = xp.stack([lx, ly, lz], -1)
        moving = (xp.sum(velocity * velocity, -1) >= 0.0001) & valid
        st["e_velocity"] = xp.where(valid[..., None], velocity, st["e_velocity"])
        # A wing's lifting line works with the section's lift slope (what the wing's span does
        # to it is the downwash, found below); the others with the finite wing's.
        slope = xp.where(self.lifting, self.lift_slope, d["slope"])[..., None]
        lifting = self.lifting[..., None]  # (S, 1)
        in_plane = xp.sqrt(velocity[..., 1] ** 2 + velocity[..., 2] ** 2)  # the speed across the span

        # A wing's lifting line carries the circulation of the flow that is on, 1/2 V c a0 (alpha
        # - alpha0) of each element in the downwash of them all; an element whose flow has come
        # off is a flat plate and carries none (what the span does to a stalled wing is in the
        # plate's own coefficients). How far the flow is off is settled first, from the angles
        # the elements meet in the downwash of what is still on, in a few passes that can only
        # take more off - and not together with the circulations, which past the stall have
        # no one answer.
        zero = d["zero"][..., None]
        on_line = moving & lifting

        def bound(angle, share):
            return xp.where(on_line, 0.5 * in_plane * self.e_chord * slope * (angle - zero) * share, 0.0)

        def downwash(gamma):
            wash = (self.ll_downwash @ gamma[..., None])[..., 0]
            return xp.clip(wash, -MAX_DOWNWASH * in_plane, MAX_DOWNWASH * in_plane)

        ahead = xp.atan2(velocity[..., 1], -velocity[..., 2]) + self.e_twist
        attached = xp.zeros((B, S, E)) + 1.0
        if bool(self.lifting.any()):
            for _ in range(STALL_PASSES):  # (less on means less downwash, steeper angles, and less on still)
                circulation = (self.ll_solve @ bound(ahead, attached)[..., None])[..., 0]
                met = xp.atan2(velocity[..., 1] - downwash(circulation), -velocity[..., 2]) + self.e_twist
                attached = xp.minimum(attached, 1.0 - self._coefficients(met, slope, d, True, extra=(E,))[3])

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
            cl, cd, _, _ = self._coefficients(aoa, slope, d, True, extra=(E,))
            now = moving & going[..., None]
            st["e_aoa"] = xp.where(now, aoa, st["e_aoa"])
            st["e_cl"] = xp.where(now, cl, st["e_cl"])
            st["e_cd"] = xp.where(now, cd, st["e_cd"])
            g = going[..., None]
            # Rotors: the momentum model, taken part of the way.
            fresh, loss = self._induced(st["e_cl"], velocity)
            tip_loss = xp.where(g & valid, loss, tip_loss)
            relaxed = previous + (fresh - previous) * self.relaxation[..., None, None]
            # Wings: what is missing of the circulations is put right for all the elements together.
            missing = bound(aoa, attached) - circulation
            step = (self.ll_solve @ missing[..., None])[..., 0] * self.relaxation[..., None]
            circulation = xp.where(g & valid & lifting, circulation + step, circulation)
            wash = downwash(circulation)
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
        aoa = xp.atan2(effective[..., 1], -effective[..., 2]) + twist_now
        cl, cd, cm, flow_off = self._coefficients(aoa, slope * tip_loss, d, True, extra=(E,))
        e_area = self.e_area + xp.zeros((B, 1, 1))
        if bool(self.plain.any()):
            # Without induced velocities the elements are those of the plate a wing in one
            # piece is, which has the drag that comes of the wing's lift in its coefficients;
            # and the lift is spread along the span as the lifting line spreads it.
            whole = self._coefficients(aoa, slope * tip_loss, d, False, extra=(E,))
            cl, cd, cm = (xp.where(plain, a, b) for a, b in zip(whole[:3], (cl, cd, cm)))
            e_area = xp.where(plain, self.e_area * (self.e_loading + (1.0 - self.e_loading) * flow_off), e_area)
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
        cl = xp.clip(cl, -MAX_CL, MAX_CL)
        cd = xp.clip(cd, 0.0, MAX_CD)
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
        force = lift_dir * (cl * q * e_area)[..., None] + drag_dir * (cd * q * e_area)[..., None]
        arm = f3(relative) + offset
        moment = xp.cross(arm, force)
        pitch = cm * q * e_area * self.e_chord
        pitching = f3(left) * (-pitch)[..., None]  # about the span
        m = moving[..., None]
        total_force = xp.sum(xp.where(m, force, 0.0), 2)
        total_torque = xp.sum(xp.where(m, moment + pitching, 0.0), 2)
        push, across, turn = self._held_against_pitching(origin_y, lz, rate, self.e_chord, self.e_span, self.density[..., None], flow_off)
        there = (valid & (xp.zeros((B, 1, 1)) == 0.0))[..., None]
        push, across = xp.where(there, f3(up) * push[..., None], 0.0), xp.where(there, f3(up) * across[..., None], 0.0)
        total_force = total_force + xp.sum(push + across, 2)
        total_torque = total_torque + xp.sum(xp.cross(arm - f3(forward) * (0.5 * self.e_chord)[..., None], push)
                                             + xp.cross(arm - f3(forward) * (0.25 * self.e_chord)[..., None], across)
                                             + xp.where(there, f3(left) * turn[..., None], 0.0), 2)
        if bool(self.added_mass.any()) and dt > 0.0:
            # The fluid a thin plate takes along when it speeds up square to itself: as much as
            # a cylinder about its chord holds, rho pi (c/2)^2 a metre of span. The force is
            # that mass times the rate at which the flow's speed along the plate's normal
            # changes, taken in the plate's own frame at the middle of the chord (a quarter of
            # the chord behind the surface's origin), where it acts. (Thin aerofoil theory's
            # force without circulation, but for the part with the pitching's own rate of change.)
            on = valid & self.added_mass[..., None]
            mass = self.density[..., None] * math.pi * self.e_chord * self.e_chord / 4.0 * self.e_span * self.added_mass_coefficient[..., None]
            pitching_rate = xp.sum(angular * left, -1)[..., None]  # about the span, to the left
            self.added_mass_parts = (xp.where(on, mass, 0.0) + xp.zeros((self.num_envs, 1, 1)),
                                     arm - f3(forward) * (0.25 * self.e_chord)[..., None], up)
            if self.added_mass_as_inertia:
                return total_force, total_torque
            # (The part of that rate which comes of the plate's turning in a flow along its
            # chord is the force of _held_against_pitching, and not here again.)
            normal = origin_y - 0.25 * self.e_chord * pitching_rate
            fresh = xp.where(on & st["am_has"], mass * ((normal - st["am_normal"]) / dt - pitching_rate * lz), 0.0)
            # The change is the last step's, and so is the force: on a body lighter than the
            # fluid it takes along (a fin in water) that would go wrong, each step undoing more
            # than the one before. Taken M / (M + m) of the way from the last force, it comes to
            # what a body of the mass M with the fluid's m has: the force a step would find
            # with the two moving as one.
            if self.body_mass is not None:
                carried = xp.sum(xp.where(on, mass, 0.0), -1)
                share = (self.body_mass / (self.body_mass + carried))[..., None]
                fresh = st["am_force"] + (fresh - st["am_force"]) * share
            st["am_force"] = xp.where(on, fresh, st["am_force"])
            st["am_normal"] = xp.where(valid, normal, st["am_normal"])
            st["am_has"] = st["am_has"] | valid
            push = xp.where(on[..., None], f3(up) * fresh[..., None], 0.0)
            total_force = total_force + xp.sum(push, 2)
            total_torque = total_torque + xp.sum(xp.cross(arm - f3(forward) * (0.25 * self.e_chord)[..., None], push), 2)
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
            force, torque, _, _, _ = self._quasi_steady(fluid_velocity, forward, left, up, relative_position, dt, d, angular_velocity)
            if bool(self.blade.any()):
                bf, bt = self._blade_elements(fluid_velocity, forward, left, up, relative_position, dt, angular_velocity, d)
                blade = self.blade[..., None]
                force, torque = xp.where(blade, bf, force), xp.where(blade, bt, torque)
            return force, torque

    def step(self, velocity, forward, left, up, relative_position, dt, angular_velocity=None, wind=(0.0, 0.0, 0.0),
             current=(0.0, 0.0, 0.0)):
        """A step of dt: the forces of the flow the surfaces meet now.

        velocity: of each surface's link where the surface is. wind, current: the air's and
        the water's own velocity, (3,) or (B, 3). Returns force and torque, (B, S, 3) each.
        """
        xp = self.xp
        if angular_velocity is None:
            angular_velocity = xp.zeros((self.num_envs, self.S, 3))
        ambient = self.ambient(wind, current)

        return self.calculate(ambient - velocity, forward, left, up, relative_position, dt, angular_velocity)
