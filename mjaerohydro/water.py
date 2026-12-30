"""The water's surface: level, or with waves - a mesh of
10 x 10 squares, each 100 m wide, about the world's origin, whose corners move (0.2 m up and
down, once in 6.3 s, each at its own moment, and a fixed unevenness of up to 0.1 m), flat
triangles between them. Beyond the mesh the water is level. WaterWaves and WaterVolume of NaughtyWaterBuoyancy (see NOTICE),
for any number of points at once.

The water is also a box: as wide as the mesh, from the waves' top to 8 m below it. Only
what has reached into that box is in the water (see buoyancy.FloatingBodies.presence).

Or, in the place of that mesh, waves as water makes them (Wave, sea()): trains of waves
that each run at the speed their length gives them on deep water (w^2 = g k), one over the
other. Of these the water's own motion is known as well - its particles go round in circles
that shrink with the depth, by e^(k z), and so does what the waves add to the pressure -
which is what moves a body in waves (WaterSurface.motion(), head()). The mesh's waves are a
shape only: nothing is known of the water under them.

The world's z is up.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .backend import NumpyBackend

_PERMUTATION = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69, 142, 8, 99,
    37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32,
    57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175, 74, 165, 71, 134, 139, 48, 27, 166,
    77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54,
    65, 25, 63, 161, 1, 216, 80, 73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86,
    164, 100, 109, 198, 173, 186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212,
    207, 206, 59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163, 70,
    221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104,
    218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162, 241, 81, 51, 145, 235, 249, 14, 239, 107,
    49, 192, 214, 31, 181, 199, 106, 157, 184, 84, 204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93,
    222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78, 66, 215, 61, 156, 180,
]


def perlin_noise(x: float, y: float) -> float:
    """Ken Perlin's improved noise in two dimensions, brought to about 0 to 1."""
    perm = lambda i: _PERMUTATION[i & 255]
    fade = lambda t: t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    mix = lambda t, a, b: a + t * (b - a)

    def grad(h, x, y):
        h &= 15
        u = x if h < 8 else y
        v = y if h < 4 else (x if h in (12, 14) else 0.0)
        return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)

    fx, fy = math.floor(x), math.floor(y)
    X, Y = int(fx) & 255, int(fy) & 255
    x, y = x - fx, y - fy
    u, v = fade(x), fade(y)
    A, B = (perm(X) + Y) & 255, (perm(X + 1) + Y) & 255
    noise = mix(v, mix(u, grad(perm(A), x, y), grad(perm(B), x - 1.0, y)),
                mix(u, grad(perm(A + 1), x, y - 1.0), grad(perm(B + 1), x - 1.0, y - 1.0)))
    return (noise + 0.69) / (0.793 + 0.69)


@dataclass
class Waves:
    """WaterWaves and WaterVolume, with the scene's values."""

    enabled: bool = True
    speed: float = 1.0  # [rad/s]
    height: float = 0.2  # [m] up and down from the level
    noise_walk: float = 0.5
    noise_strength: float = 0.1  # [m] the fixed unevenness, upwards
    frequency: float = 1.0  # [rad/m]
    square: float = 100.0  # [m] a square of the mesh
    rows: int = 10
    columns: int = 10


@dataclass
class Wave:
    """One train of waves on deep water, all alike: height [m] from trough to crest,
    period [s] from one crest to the next at a place (its length is g T^2 / 2 pi),
    direction [deg] it runs in, from the world's x towards y, phase [deg] at the origin at
    time 0 (0: a crest)."""

    height: float = 0.4
    period: float = 4.0
    direction: float = 0.0
    phase: float = 0.0


def sea(significant_height=0.5, peak_period=5.0, direction=0.0, spread=30.0, components=24, seed=0):
    """A wind sea as a list of Wave: the spectrum of Pierson and Moskowitz (in Bretschneider's
    form) for the significant wave height [m] (the mean of the highest third: four times the
    root mean square of the surface) and the period [s] of its peak, cut into trains of equal
    energy, with phases by chance (seed) and directions [deg] about the main one by chance too,
    as cos^2 within the given spread to each side (0: all one way)."""
    rng = np.random.default_rng(seed)
    share = (np.arange(components) + 0.5) / components  # of the energy below each train's frequency
    period = peak_period * (-np.log(share) / 1.25) ** 0.25
    height = 2.0 * math.sqrt(2.0 * significant_height ** 2 / 16.0 / components)
    # (cos^2 over -90 to 90 degrees, brought to the spread: by its distribution, turned round.)
    u = rng.uniform(-1.0, 1.0, components)
    aside = np.zeros(components)
    for _ in range(60):
        aside = aside - ((aside + 0.5 * np.sin(2.0 * aside)) / (0.5 * math.pi) - u) / np.maximum((1.0 + np.cos(2.0 * aside)) / (0.5 * math.pi), 1e-3)
        aside = np.clip(aside, -0.5 * math.pi, 0.5 * math.pi)
    aside = aside * (spread / 90.0)
    phase = rng.uniform(0.0, 360.0, components)
    return [Wave(height=height, period=float(period[i]), direction=direction + math.degrees(float(aside[i])), phase=float(phase[i]))
            for i in range(components)]


@dataclass
class Extent:
    """The box something has to reach into to be in the water."""

    bounded: bool = True  # False: as wide and as deep as one likes (the top stays)
    height: float = 8.0  # [m] of the box, from its top down


class WaterSurface:
    """level: a number, or an array that goes with the points asked for (one level an
    environment: shape (B, 1, 1) for points (B, L, V, 3)). waves: Waves (the mesh), or
    trains of waves: a Wave, or a list of them (sea()). gravity: what the trains run by."""

    def __init__(self, level=0.0, waves=None, extent: Extent | None = None, backend=None, gravity=9.81):
        self.xp = xp = backend or NumpyBackend()
        self.level, self.gravity = level, gravity
        self.given = waves
        self.extent = extent or Extent()
        trains = [waves] if isinstance(waves, Wave) else list(waves) if isinstance(waves, (list, tuple)) else None
        self.moves = trains is not None  # the water's own motion is known
        if self.moves:
            self.waves = Waves(enabled=False, height=sum(0.5 * abs(t.height) for t in trains), noise_strength=0.0)
            w = [2.0 * math.pi / t.period for t in trains]
            k = [x * x / gravity for x in w]
            self.amplitude, self.rate, self.number = xp.array([0.5 * t.height for t in trains]), xp.array(w), xp.array(k)
            self.way = xp.array([[math.cos(math.radians(t.direction)), math.sin(math.radians(t.direction))] for t in trains]).reshape((-1, 2))
            self.phase = xp.array([math.radians(t.phase) for t in trains])
            self._noise = xp.zeros((1,))
            return
        self.waves = w = waves or Waves()
        # The unevenness of each corner stays as it is: worked out once.
        table = [[perlin_noise((c - 0.5 * w.columns) * w.square * w.frequency + w.noise_walk,
                               (r - 0.5 * w.rows) * w.square * w.frequency) for c in range(w.columns + 1)] for r in range(w.rows + 1)]
        self._noise = xp.array(np.array(table).reshape(-1))

    def top(self):
        """The top of the water's box: the level, the waves' height and their unevenness above it."""
        return self.level + self.waves.height + self.waves.noise_strength

    def reaches(self, lowest, highest):
        """Whether boxes of the world (their lowest and highest corners, (..., 3)) reach into
        the water's."""
        w, top = self.waves, self.top()
        under = ~(lowest[..., 2] > top)
        if not self.extent.bounded:
            return under
        if self.moves:  # trains of waves are everywhere
            return under & (highest[..., 2] >= top - self.extent.height)
        half_x, half_y = 0.5 * w.rows * w.square, 0.5 * w.columns * w.square
        return (under & (highest[..., 2] >= top - self.extent.height) & (lowest[..., 0] <= half_x) & (highest[..., 0] >= -half_x)
                & (lowest[..., 1] <= half_y) & (highest[..., 1] >= -half_y))

    def corner_height(self, r, c, time):
        """The height of the mesh's corner in row r and column c (whole numbers, as floats or
        ints, in arrays or not)."""
        xp, w = self.xp, self.waves
        if not w.enabled:
            return self.level + 0.0 * r
        wx, wz = (c - 0.5 * w.columns) * w.square, (r - 0.5 * w.rows) * w.square
        noise = xp.take(self._noise, r * (w.columns + 1) + c)
        return self.level + xp.sin(time * w.speed + (wx + self.level + wz) * w.frequency) * w.height + noise * w.noise_strength

    def at(self, point, time=0.0):
        """The surface over (or under) points (..., 3) at a time [s] (a number, or an array
        that goes with the points): its height (...) and its normal, upwards (..., 3)."""
        xp, w = self.xp, self.waves
        zeros = point[..., 0] * 0.0
        flat_level = zeros + self.level
        flat_normal = xp.stack([zeros, zeros, zeros + 1.0], -1)
        if self.moves:
            turn = self._turn(point, time)
            high = self.amplitude * xp.cos(turn)
            steep = -self.amplitude * self.number * xp.sin(turn)  # the slope along each train's way
            slope_x, slope_y = xp.sum(steep * self.way[:, 0], -1), xp.sum(steep * self.way[:, 1], -1)
            size = xp.sqrt(slope_x * slope_x + slope_y * slope_y + 1.0)
            return flat_level + xp.sum(high, -1), xp.stack([-slope_x / size, -slope_y / size, 1.0 / size], -1)
        if not w.enabled:
            return flat_level, flat_normal
        # In the axes the waves' phases are made of (y up): x is the world's -y, y the
        # height, z the world's x.
        ux, uy, uz = -point[..., 1], point[..., 2], point[..., 0]
        x = xp.ceil(ux / w.square + 0.5 * w.columns)
        z = xp.ceil(uz / w.square + 0.5 * w.rows)
        beyond = (x <= 0) | (z <= 0) | (x >= w.columns + 1) | (z >= w.rows + 1)
        x, z = xp.clip(x, 1.0, float(w.columns)), xp.clip(z, 1.0, float(w.rows))

        def corner(r, c):
            return xp.stack([(c - 0.5 * w.columns) * w.square, self.corner_height(r, c, time) + zeros, (r - 0.5 * w.rows) * w.square], -1)

        far, near, p1, p2 = corner(z, x), corner(z - 1, x - 1), corner(z - 1, x), corner(z, x - 1)
        here = xp.stack([ux, uy, uz], -1)
        p0 = xp.where((xp.sum((here - far) ** 2, -1) < xp.sum((here - near) ** 2, -1))[..., None], far, near)
        n = xp.cross(p1 - p0, p2 - p0)
        size = xp.sqrt(xp.sum(n * n, -1))
        n = n * (xp.where(n[..., 1] < 0.0, -1.0, 1.0) / xp.where(size < 1e-12, 1.0, size))[..., None]
        flat = beyond | (size < 1e-12) | (n[..., 1] < 1e-9)
        ny = xp.where(flat, 1.0, n[..., 1])
        level = (-(ux * n[..., 0]) - uz * n[..., 2] + xp.sum(p0 * n, -1)) / ny
        normal = xp.stack([n[..., 2], -n[..., 0], n[..., 1]], -1)  # back into the world's axes
        return xp.where(flat, flat_level, level), xp.where(flat[..., None], flat_normal, normal)

    # ---- the water's own motion, of trains of waves ----------------------------------------

    def _turn(self, point, time):
        """Where in its turn each train is at points (..., 3): (..., N) [rad], 0 at a crest."""
        along = point[..., 0:1] * self.way[:, 0] + point[..., 1:2] * self.way[:, 1]
        time = time[..., None] if len(tuple(getattr(time, "shape", ()))) else time
        return self.number * along - self.rate * time + self.phase

    def _under(self, point, time):
        """Each train's turn, its cosine, the points' height over the level, and how much
        of each train there is at that height: e^(k z), as the waves' own flow has it - in
        the crests above the level too, up to the waves' top."""
        xp = self.xp
        turn = self._turn(point, time)
        high = point[..., 2] - self.level
        return turn, xp.cos(turn), high, xp.exp(self.number * xp.minimum(high, self.waves.height)[..., None])

    def head(self, point, time=0.0):
        """The water's pressure at points (..., 3), as the depth of still water that has it
        [m]: the depth under the level, with what of each wave over the point is left at
        its depth, sum of a e^(k z) cos, less what the water's own speed takes of it
        (Bernoulli: u^2 / 2 g, against the level's in the mean). This is the pressure of the waves' own
        flow: where it falls, the water is quickened as motion() says, exactly. 0 at the
        surface (but for the square of the waves' steepness), below zero above it; far
        down, the depth under the level. Without trains of waves: the depth under the
        surface."""
        xp = self.xp
        if not self.moves:
            return self.at(point, time)[0] - point[..., 2]
        turn, cosine, high, left = self._under(point, time)
        sine = xp.sin(turn)
        fast = lambda share: (xp.sum(self.amplitude * self.rate * share * cosine * self.way[:, 0], -1) ** 2
                              + xp.sum(self.amplitude * self.rate * share * cosine * self.way[:, 1], -1) ** 2
                              + xp.sum(self.amplitude * self.rate * share * sine, -1) ** 2)
        return -high + xp.sum(self.amplitude * left * cosine, -1) - (fast(left) - xp.sum((self.amplitude * self.rate) ** 2, -1)) / (2.0 * self.gravity)

    def motion(self, point, time=0.0):
        """How the water moves at points (..., 3) and how that changes: its velocity [m/s]
        and the acceleration [m/s2] of the water that is there (which goes on with the
        water: du/dt + (u grad) u), (..., 3) each. Each train's particles go round at
        a w e^(k z), forwards in the crest. Without trains of waves: none."""
        xp = self.xp
        if not self.moves:
            return point * 0.0, point * 0.0
        turn, cosine, high, left = self._under(point, time)
        sine = xp.sin(turn)
        round_ = self.amplitude * self.rate * left
        forward, up = round_ * cosine, round_ * sine
        gather = lambda along, upward: xp.stack([xp.sum(along * self.way[:, 0], -1), xp.sum(along * self.way[:, 1], -1), xp.sum(upward, -1)], -1)
        velocity = gather(forward, up)
        # Going on with the water: along each train's way s, d/ds of (forward, up) is k (-up, forward), and d/dz is k (forward, up).
        along = velocity[..., 0:1] * self.way[:, 0] + velocity[..., 1:2] * self.way[:, 1]
        rising = velocity[..., 2:3]
        faster = round_ * self.rate * sine + self.number * (-along * up + rising * forward)
        upper = -round_ * self.rate * cosine + self.number * (along * forward + rising * up)
        return velocity, gather(faster, upper)
