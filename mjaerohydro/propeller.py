"""Propellers and rotors, in air and in water: thrust, torque, and what a flow from the side
does (the force in the disc's plane and the moments about it), from the blades' shape.

Blade elements and momentum: each blade is cut into pieces along its radius, each a wing
section in the flow it meets - its own turning, the flow along the axis and across it, and
what the propeller itself draws through the disc (the induced velocity). That is found, ring
by ring of the disc, from the thrust the ring's blade pieces have being what the water or
air going through the ring is sped up by (Glauert):
    dT = 4 pi r rho F v sqrt(Vt^2 + (Va + v)^2) dr,
v the induced velocity at the disc, Va the flow along the axis, Vt across it, F Prandtl's
loss at the blades' tips and roots. The same for the torque gives the swirl. A propeller
going down through its own wake (or one braking a flow) has no such balance between the
states of drawing the flow through and of being blown through: there the measured curve of
Glauert (as Buhl wrote it) is taken up to no flow through the disc, and from there one that
leads over to standing still. (In truth the thrust shakes there: the vortex ring.)

All of this depends only on the directions of the flow, not on its speed (the sections'
lift and drag are taken as the same at every Reynolds number): it is worked out once for
each propeller, as a table over those directions, and looked up from then on.

Not in this: what the speed of sound does at the blades' tips, cavitation and air drawn
down to a propeller near the water's surface, blades that flap or bend, the time the wake
takes to follow a change, and what the propeller's wake does to anything behind it.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

from .aero import AIR, AUTO, WATER
from .backend import NumpyBackend

PLACE = 0.7  # of the radius: where the blade's speed is taken for the directions of the flow
ALONG, ACROSS = 61, 9  # the table: directions of the flow along the axis (3 degrees apart) and across it
RINGS, ROUND = 10, 8  # rings of the disc, and places round each
COEFFICIENTS = 4  # thrust, the force along the flow across, torque, the moment about the flow across


@dataclass
class Propeller:
    """A propeller or a rotor on a site of the model: at the site's place, pushing along
    the site's z when it turns as it is made to (speed > 0).

    diameter, pitch [m]: as propellers are named (10 x 4.7 inches: 0.254, 0.119): pitch is
    how far a turn would take it forward through something solid, so a blade stands at
    atan(pitch / (2 pi r)) to the disc at the radius r. chord [m]: how wide a blade is (in
    the mean). stations: instead of pitch and chord, the blade as measured: (r / R, chord
    [m], angle to the disc [deg]) at some radii.
    """

    site: str = ""
    diameter: float = 0.25
    pitch: float = 0.12
    blades: int = 2
    chord: float = 0.02
    stations: tuple = ()
    hub: float = 0.15  # the hub's radius, against the propeller's
    turns: int = 1  # the way it turns to push along its axis: 1 by the right hand about the axis (counter-clockwise seen from ahead), -1 the other
    fluid_medium: int = AUTO  # AIR, WATER, or AUTO: by how much of the disc is under water
    axis: tuple = (0.0, 0.0, 1.0)  # in the site's frame
    joint: str = ""  # a hinge whose speed is the propeller's (MuJoCo); without, set_propeller_speed()
    # The blades' sections:
    lift_slope: float = 2.0 * math.pi  # [1/rad]
    zero_lift_aoa: float = 0.0  # [deg], below zero for a section arched towards the side it pushes from
    stall_angle: float = 12.0  # [deg] from the angle of no lift
    drag_coefficient: float = 0.015  # of the section below the stall

    def _key(self):
        return (self.diameter, self.pitch, self.blades, self.chord, tuple(tuple(s) for s in self.stations), self.hub, self.lift_slope,
                self.zero_lift_aoa, self.stall_angle, self.drag_coefficient)


def section(spec: Propeller, aoa, backwards=False):
    """Lift and drag coefficients of the blade's section at angles of attack [rad], any:
    below the stall the slope and the section's drag; with the flow off, a flat plate's
    (normal force 2 sin); between the two over five degrees. backwards: turning the other
    way, the arch is the other way up."""
    aoa = (np.asarray(aoa, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi
    zero = math.radians(spec.zero_lift_aoa) * (-1.0 if backwards else 1.0)
    off = np.clip((np.abs(aoa - zero) - math.radians(spec.stall_angle)) / math.radians(5.0), 0.0, 1.0)
    off = off * off * (3.0 - 2.0 * off)
    lift = (1.0 - off) * spec.lift_slope * (aoa - zero) + off * 2.0 * np.sin(aoa) * np.cos(aoa)
    drag = spec.drag_coefficient + off * 2.0 * np.sin(aoa) ** 2
    return lift, drag


def _blade(spec: Propeller):
    """The rings' radii, the blade's chord and its angle to the disc there, and a ring's
    width: all against the radius."""
    R = 0.5 * spec.diameter
    width = (1.0 - spec.hub) / RINGS
    r = spec.hub + (np.arange(RINGS) + 0.5) * width
    if len(spec.stations):
        at = np.array(sorted(spec.stations), dtype=float)
        return r, np.interp(r, at[:, 0], at[:, 1]) / R, np.radians(np.interp(r, at[:, 0], at[:, 2])), width
    return r, np.full(RINGS, spec.chord / R), np.arctan(spec.pitch / (2.0 * math.pi * r * R)), width


def _through(v, along, across, loss):
    """What goes through a ring that the induced velocity v is in, times v: Glauert's
    v sqrt(Vt^2 + (Va + v)^2) where the flow goes one way through the disc, and the measured
    curve where it does not (see above). Rises with v throughout."""
    size, flow = np.abs(v), np.abs(along)
    against = v * along < 0.0  # the propeller holds the flow back (or goes down through its wake)
    a = size / np.where(flow > 0.0, flow, 1.0)
    one_way = loss * size * np.abs(along + v)
    measured = (2.0 / 9.0) * flow * flow + (loss - 10.0 / 9.0) * size * flow + (25.0 / 18.0 - loss) * size * size
    back = 0.5 * size * flow + loss * size * (size - flow)
    axial = np.where(against & (flow > 0.0), np.where(a <= 0.4, one_way, np.where(a <= 1.0, measured, back)), one_way)
    return np.sign(v) * np.sqrt((loss * v * across) ** 2 + axial ** 2)


@functools.lru_cache(maxsize=64)
def _table(key, backwards):
    spec = Propeller(diameter=key[0], pitch=key[1], blades=key[2], chord=key[3], stations=key[4], hub=key[5], lift_slope=key[6],
                     zero_lift_aoa=key[7], stall_angle=key[8], drag_coefficient=key[9])
    r, chord, angle, width = _blade(spec)
    count = spec.blades
    beta = np.linspace(-0.5 * math.pi, 0.5 * math.pi, ALONG)[:, None, None, None]
    gamma = np.linspace(0.0, 0.5 * math.pi, ACROSS)[None, :, None, None]
    # The flow of speed 1, by its directions: the blade's own at 0.7 R, along the axis, across.
    turning = np.cos(beta) * np.cos(gamma) / PLACE * (1.0 + 0.0 * r)[None, None, :, None]  # rad/s, R = 1
    along, across = np.sin(beta) * np.cos(gamma), np.sin(gamma) + 0.0 * beta
    r4, chord4, angle4 = r[None, None, :, None], chord[None, None, :, None], angle[None, None, :, None]
    psi = (np.arange(ROUND) + 0.5) * (2.0 * math.pi / ROUND)
    psi = psi[None, None, None, :]

    def loss(v):
        sine = np.abs(along + v) / np.sqrt((along + v) ** 2 + (turning * r4) ** 2 + 1e-12)
        sine = np.maximum(sine, 1e-6)
        tip = np.minimum(0.5 * count * (1.0 - r4) / (r4 * sine), 50.0)
        root = np.minimum(0.5 * count * (r4 - spec.hub) / (spec.hub * sine), 50.0) if spec.hub > 0.0 else 50.0
        return np.maximum((2.0 / math.pi) ** 2 * np.arccos(np.exp(-tip)) * np.arccos(np.exp(-root)), 1e-3)

    def blades(v, swirl):
        """The blades' forces in a ring, for each metre of radius, in the mean round the
        disc: along the axis, against the turning, and both by where round the disc."""
        with_turn = turning * r4 - swirl + across * np.sin(psi)
        through = along + v + 0.0 * psi
        speed = np.sqrt(with_turn ** 2 + through ** 2)
        lift, drag = section(spec, angle4 - np.arctan2(through, with_turn), backwards)
        axial = 0.5 * speed * chord4 * (lift * with_turn - drag * through)
        against = 0.5 * speed * chord4 * (lift * through + drag * with_turn)
        mean = lambda x: count * np.mean(x, -1, keepdims=True)
        # (Nothing is left square to the flow across: the two halves of the disc, before
        # and behind, meet the same flow.)
        return mean(axial), mean(against * np.sin(psi)), r4 * mean(against), r4 * mean(axial * np.sin(psi))

    swirl = np.zeros((ALONG, ACROSS, RINGS, 1))
    for _ in range(5):
        low, high = np.full(swirl.shape, -6.0), np.full(swirl.shape, 6.0)
        for _ in range(34):  # the induced velocity at which the blades' thrust is the flow's gain
            v = 0.5 * (low + high)
            over = blades(v, swirl)[0] > 4.0 * math.pi * r4 * _through(v, along, across, loss(v))
            low, high = np.where(over, v, low), np.where(over, high, v)
        v = 0.5 * (low + high)
        parts = blades(v, swirl)
        # The swirl: the torque is what the flow through the ring is set turning by.
        carried = np.where(np.abs(v) > 1e-6, np.abs(_through(v, along, across, loss(v))) / np.maximum(np.abs(v), 1e-6),
                           loss(v) * np.sqrt(along ** 2 + across ** 2))
        fresh = parts[2] / (4.0 * math.pi * r4 ** 3 * np.maximum(carried, 1e-3))
        limit = 0.5 * np.abs(turning * r4)
        swirl = 0.5 * swirl + 0.5 * np.clip(fresh, -limit, limit)
    # Against 1/2 rho q pi R^2 (and R more for the moments), q the three speeds' squares.
    table = np.stack([np.sum(p[..., 0], -1) * width / (0.5 * math.pi) for p in blades(v, swirl)], -1)
    table[:, 0, [1, 3]] = 0.0  # no flow across: nothing to tell one side from another
    table.setflags(write=False)
    return table


def table(spec: Propeller, backwards=False):
    """The propeller's forces against 1/2 rho q pi R^2 and its moments against that times
    R, q = Va^2 + Vt^2 + (0.7 w R)^2, by the directions of the flow: (ALONG, ACROSS, 4) over
    atan2(Va, 0.7 w R) from -90 to 90 degrees and atan2(Vt, sqrt(Va^2 + (0.7 w R)^2)) from 0
    to 90. The four: thrust; the force along the flow across the disc (the blade that goes
    against that flow is held back more than the other is let go); the torque that holds the
    turning back; the moment about the flow across (the blade that goes against it lifts
    more). For one that turns by the right hand about its axis. backwards: turned the other
    way, pushing the other way."""
    return _table(spec._key(), bool(backwards) and spec.zero_lift_aoa != 0.0)


def coefficients(spec: Propeller, advance_ratio):
    """KT = T / (rho n^2 D^4) and KQ = Q / (rho n^2 D^5) at the advance ratios
    J = V / (n D), n in turns a second: how a propeller's thrust and torque are given in its
    data sheet. For a flow along the axis from ahead (J >= 0) or from behind."""
    J = np.asarray(advance_ratio, dtype=float)
    own = PLACE * math.pi
    grid = np.linspace(-0.5 * math.pi, 0.5 * math.pi, ALONG)
    data = table(spec)[:, 0, :]
    q = J * J + own * own
    return (0.5 * q * (math.pi / 4.0) * np.interp(np.arctan2(J, own), grid, data[:, 0]),
            0.5 * q * (math.pi / 8.0) * np.interp(np.arctan2(J, own), grid, data[:, 2]))


class Propellers:
    """A robot's P propellers in B environments."""

    def __init__(self, specs, num_envs=1, backend=None, air_density=1.225, water_density=1000.0):
        self.xp = xp = backend or NumpyBackend()
        self.specs, self.P, self.num_envs = list(specs), len(specs), num_envs
        self.air_density, self.water_density = air_density, water_density
        self.radius = xp.array([0.5 * s.diameter for s in self.specs])
        self.turns = xp.array([1.0 if s.turns >= 0 else -1.0 for s in self.specs])
        self.in_water = xp.array([{AIR: 0.0, WATER: 1.0}.get(s.fluid_medium, -1.0) for s in self.specs])  # -1: by the water's level
        # The tables, one after another: forwards and backwards of each propeller.
        tables = [np.asarray(table(s, back)).reshape(-1, COEFFICIENTS) for s in self.specs for back in (False, True)]
        self.tables = xp.array(np.concatenate(tables)) if tables else xp.zeros((0, COEFFICIENTS))
        self.first = xp.array([2.0 * p * ALONG * ACROSS for p in range(self.P)])
        self.speed = xp.zeros((num_envs, self.P))

    def set_speed(self, speed):
        """How fast each turns [rad/s], (B, P) or what goes with it: above zero pushing
        along its axis, below zero turned the other way."""
        self.speed = self.xp.zeros((self.num_envs, self.P)) + self.xp.array(speed)

    def share_under(self, position, axis, level):
        """How much of each disc is under water, by where its hub is: (B, P), 0 to 1."""
        xp = self.xp
        stands = self.radius * xp.sqrt(xp.clip(1.0 - axis[..., 2] ** 2, 0.0, 1.0))  # how far the disc reaches up and down
        deep = level - position[..., 2]
        by_level = xp.where(stands > 1e-9, xp.clip(0.5 + 0.5 * deep / xp.where(stands > 1e-9, stands, 1.0), 0.0, 1.0),
                            xp.where(deep > 0.0, 1.0, 0.0))
        return xp.where(self.in_water < 0.0, by_level, self.in_water + 0.0 * by_level)

    def _in(self, axis, velocity, fluid, density):
        """The force and the moment about the hub in a fluid of the given density that moves
        as given, (B, P, 3) each."""
        xp = self.xp
        speed = self.speed
        way = xp.where(speed < 0.0, -1.0, 1.0)  # forwards, or turned the other way
        flow = fluid - velocity  # the fluid as the hub meets it
        along = -xp.sum(flow * axis, -1)  # from ahead
        level = flow + along[..., None] * axis
        across = xp.sqrt(xp.sum(level * level, -1))
        # (Where there is no flow across, any direction across will do: nothing is along it.)
        spare = xp.stack([axis[..., 1], axis[..., 2], axis[..., 0]], -1)
        spare = xp.cross(axis, spare)
        spare = spare / xp.sqrt(xp.maximum(xp.sum(spare * spare, -1), 1e-12))[..., None]
        e_t = xp.where((across > 1e-9)[..., None], level / xp.where(across > 1e-9, across, 1.0)[..., None], spare)
        own = PLACE * xp.abs(speed) * self.radius
        q = along * along + across * across + own * own
        # The table's two directions, and the four entries about them.
        x = (xp.atan2(way * along, own) / math.pi + 0.5) * (ALONG - 1)
        y = xp.atan2(across, xp.sqrt(along * along + own * own)) / (0.5 * math.pi) * (ACROSS - 1)
        i = xp.clip(xp.ceil(x) - 1.0, 0.0, ALONG - 2.0)
        j = xp.clip(xp.ceil(y) - 1.0, 0.0, ACROSS - 2.0)
        fx, fy = (x - i)[..., None], (y - j)[..., None]
        base = self.first + xp.where(way < 0.0, 1.0, 0.0) * (ALONG * ACROSS)
        pick = lambda di, dj: xp.take(self.tables, base + (i + di) * ACROSS + (j + dj))
        c = ((1.0 - fx) * ((1.0 - fy) * pick(0, 0) + fy * pick(0, 1)) + fx * ((1.0 - fy) * pick(1, 0) + fy * pick(1, 1)))
        size = (0.5 * density * q * math.pi * self.radius ** 2)[..., None]
        hand = self.turns * way
        force = size * ((way * c[..., 0])[..., None] * axis + c[..., 1:2] * e_t)
        moment = size * self.radius[..., None] * ((-hand * c[..., 2])[..., None] * axis + (self.turns * c[..., 3])[..., None] * e_t)
        return force, moment

    def forces(self, axis, velocity, wind=(0.0, 0.0, 0.0), current=(0.0, 0.0, 0.0), under=0.0):
        """The force of each propeller at its hub and its moment about it, in the world:
        (B, P, 3) each. axis: the way it pushes, (B, P, 3). velocity: of its hub. wind,
        current: the air's and the water's own velocity where it is, (3,), (B, 3) or
        (B, P, 3). under: how much of the disc is under water (share_under()), (B, P): the
        water's forces by that share and the air's by the rest."""
        xp = self.xp
        zero = xp.zeros((self.num_envs, self.P, 3))
        spread = lambda u: zero + (u if len(tuple(getattr(u, "shape", ()))) == 3 else xp.array(u).reshape((-1, 1, 3)))
        under = xp.zeros((self.num_envs, self.P)) + under
        with xp.errstate():
            air = self._in(axis, velocity, spread(wind), self.air_density)
            water = self._in(axis, velocity, spread(current), self.water_density)
            share = under[..., None]
            force, moment = air[0] + (water[0] - air[0]) * share, air[1] + (water[1] - air[1]) * share
            sound = (xp.isfinite(xp.sum(force, -1)) & xp.isfinite(xp.sum(moment, -1)))[..., None]
            return xp.where(sound, force, 0.0), xp.where(sound, moment, 0.0)
