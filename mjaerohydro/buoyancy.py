"""Buoyancy and the water's resistance on floating bodies, for any number
of environments at once (see NOTICE for where the models come from).

A link's collision shape is cut into (up to) eight voxels, and each pushes up by its share of
the weight of the water the link displaces, as far as it is under water
(ArticulationFloatingObject of NaughtyWaterBuoyancy). A 'hydrodynamic' link also meets
the water's resistance (HydrodynamicFloatingObject, after MARUS's boat physics): friction
along the water's surface, pressure and suction against rising and sinking, slamming, and
the air's resistance on what is above the water.

Arrays have the environments first and the robot's floating links second: (B, L, ...); the
voxels come third, padded to eight. R is the link's attitude, (B, L, 3, 3), world from link.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .backend import NumpyBackend
from .water import WaterSurface

NORMALIZED_VOXEL = 0.5  # ArticulationFloatingObject.normalizedVoxelSize
# The drag coefficients of blunt bodies in a fast flow (Reynolds numbers of 1e4 and more), on
# the area they show the flow: a cube face on, a sphere, a short cylinder end on and side on.
# A mesh is taken for something between.
DRAG_OF_A_BOX, DRAG_OF_A_SPHERE, DRAG_OF_A_CYLINDERS_END, DRAG_OF_A_CYLINDERS_SIDE, DRAG_OF_A_MESH = 1.05, 0.47, 0.82, 1.17, 1.0
# Where the drag of a voxel's part of the body is taken: further out than the voxel's middle,
# at Gauss's two places of each side, so that the drag of a body that turns while it moves
# (which goes with the square of the distance from the middle) sums as over the whole of it.
DRAG_PLACE = 2.0 / math.sqrt(3.0)

FROM_DENSITY, FROM_GEOMETRY, EXPLICIT = 0, 1, 2  # how much water a link displaces when all under
BOX, SPHERE, CYLINDER, MESH = 0, 1, 2, 3


@dataclass
class Shape:
    """A shape in its body's (link's) frame."""

    kind: int = BOX
    size: tuple = (0.0, 0.0, 0.0)  # box: its sides; sphere: radius; cylinder: radius, length
    origin_xyz: tuple = (0.0, 0.0, 0.0)
    origin_quat: tuple = (1.0, 0.0, 0.0, 0.0)  # w x y z
    vertices: list = field(default_factory=list)  # mesh: in the collision's frame, scaled
    triangles: list = field(default_factory=list)


@dataclass
class HydroParameters:
    """HydrodynamicParameters, with its defaults."""

    water_density: float = 1027.0  # [kg/m3] of the resistance (the buoyancy takes the water's own)
    air_density: float = 1.225
    water_viscosity: float = 0.000001  # [m2/s]
    velocity_reference: float = 1.0  # [m/s]
    c_pd1: float = 10.0  # pressure drag: linear, quadratic, falloff
    c_pd2: float = 10.0
    f_p: float = 0.5
    c_sd1: float = 10.0  # suction drag
    c_sd2: float = 10.0
    f_s: float = 0.5
    slamming_power: float = 2.0
    max_acceleration: float = 10.0
    slamming_multiplier: float = 1.0
    air_resistance_coefficient: float = 0.1
    enable_viscous_resistance: bool = True
    enable_pressure_drag: bool = True
    enable_slamming_force: bool = True
    enable_air_resistance: bool = True


@dataclass
class BuoyancySpec:
    """A floating (or sinking) shape, with the water's resistance if 'hydrodynamic'. The shape
    is that of the geom named, or of the first geom of the body named (box, sphere, cylinder
    or mesh); mujoco.py reads it from the model."""

    geom: str = ""
    body: str = ""
    density: float = 1.0  # against water's; 1 neither floats nor sinks
    mode: int = FROM_DENSITY
    explicit_volume: float = 0.0  # [m3]
    shape: Shape = field(default_factory=Shape)
    hydrodynamic: bool = False
    hydro: HydroParameters = field(default_factory=HydroParameters)
    drag_coefficient: float = -1.0  # of the form drag, on the area shown to the flow; below 0: by the shape
    # Worked out by prepare():
    voxel_size: tuple = (0.0, 0.0, 0.0)  # half the shape's box along the link's axes
    geometric_volume: float = 0.0  # [m3] of the shape
    voxels: list = field(default_factory=list)  # their middles, in the link's frame
    link_vertices: list = field(default_factory=list)  # mesh: the vertices in the link's frame


def _axes(quat):
    """The collision's axes in the link's frame: axes[k] is axis k."""
    w, x, y, z = quat
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
                     [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
                     [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]])


def _extent_along(spec, d):
    """How far the shape reaches along the unit direction d (in the link's frame), end to end."""
    shape, axes = spec.shape, _axes(spec.shape.origin_quat)
    if shape.kind == BOX:
        return float(sum(abs(np.dot(d, axes[k])) * shape.size[k] for k in range(3)))
    if shape.kind == SPHERE:
        return 2.0 * shape.size[0]
    if shape.kind == CYLINDER:
        along = float(np.dot(d, axes[2]))
        return abs(along) * shape.size[1] + 2.0 * shape.size[0] * math.sqrt(max(0.0, 1.0 - along * along))
    if not len(spec.link_vertices):
        return 0.0
    s = np.asarray(spec.link_vertices) @ np.asarray(d)
    return float(s.max() - s.min())


def _inside(spec, point, reach, outward):
    """ColliderUtils.IsPointInsideCollider: a ray from the point towards the collision's
    origin; inside when it does not meet the shape from outside."""
    shape, axes = spec.shape, _axes(spec.shape.origin_quat)
    p = axes @ (np.asarray(point) - np.asarray(shape.origin_xyz))  # in the collision's frame
    if shape.kind == BOX:
        return bool(all(abs(p[k]) <= shape.size[k] / 2 for k in range(3)))
    if shape.kind == SPHERE:
        return bool(p @ p <= shape.size[0] ** 2)
    if shape.kind == CYLINDER:
        return bool(p[0] ** 2 + p[1] ** 2 <= shape.size[0] ** 2 and abs(p[2]) <= shape.size[1] / 2)
    distance = math.sqrt(p @ p)
    if distance < 1e-12:
        return True
    direction = -p / distance
    vertices = np.asarray(shape.vertices, dtype=float)
    for t in shape.triangles:
        a = vertices[t[0]]
        e1, e2 = vertices[t[1]] - a, vertices[t[2]] - a
        if np.dot(direction, np.cross(e1, e2)) * (1.0 if outward else -1.0) >= 0.0:
            continue  # met from behind: not a hit
        h = np.cross(direction, e2)  # Moeller and Trumbore
        det = np.dot(e1, h)
        if abs(det) < 1e-15:
            continue
        s = p - a
        u = np.dot(s, h) / det
        q = np.cross(s, e1)
        v = np.dot(direction, q) / det
        along = np.dot(e2, q) / det
        if u >= 0.0 and v >= 0.0 and u + v <= 1.0 and 1e-9 < along <= reach:
            return False
    return True


def drag_areas(spec: BuoyancySpec):
    """Drag coefficient times the area the shape shows a flow along each of its own axes
    [m2]: (3,). (A cylinder's axis is its z.)"""
    shape, given = spec.shape, spec.drag_coefficient
    cd = lambda by_shape: given if given >= 0.0 else by_shape
    if shape.kind == BOX:
        x, y, z = (abs(v) for v in shape.size[:3])
        return [cd(DRAG_OF_A_BOX) * a for a in (y * z, x * z, x * y)]
    if shape.kind == SPHERE:
        return [cd(DRAG_OF_A_SPHERE) * math.pi * shape.size[0] ** 2] * 3
    if shape.kind == CYLINDER:
        side = cd(DRAG_OF_A_CYLINDERS_SIDE) * 2.0 * abs(shape.size[0] * shape.size[1])
        return [side, side, cd(DRAG_OF_A_CYLINDERS_END) * math.pi * shape.size[0] ** 2]
    vertices = np.asarray(shape.vertices, dtype=float).reshape(-1, 3)
    shown = np.zeros(3)
    for t in shape.triangles:  # a closed surface shows half of what its faces show
        shown += 0.25 * np.abs(np.cross(vertices[t[1]] - vertices[t[0]], vertices[t[2]] - vertices[t[0]]))
    return [cd(DRAG_OF_A_MESH) * float(a) for a in shown]


def prepare(spec: BuoyancySpec) -> BuoyancySpec:
    """The shape's volume and its voxels: the shape's box along the link's axes cut in two
    along each, the eight middles kept where they are inside the shape."""
    shape, axes = spec.shape, _axes(spec.shape.origin_quat)
    outward = True
    if shape.kind == BOX:
        spec.geometric_volume = abs(shape.size[0] * shape.size[1] * shape.size[2])
    elif shape.kind == SPHERE:
        spec.geometric_volume = 4.0 / 3.0 * math.pi * shape.size[0] ** 3
    elif shape.kind == CYLINDER:
        spec.geometric_volume = math.pi * shape.size[0] * shape.size[0] * shape.size[1]
    else:
        vertices = np.asarray(shape.vertices, dtype=float).reshape(-1, 3)
        six = sum(float(np.dot(vertices[t[0]], np.cross(vertices[t[1]], vertices[t[2]]))) for t in shape.triangles)
        outward = six >= 0.0
        spec.geometric_volume = abs(six) / 6.0
        spec.link_vertices = [tuple(np.asarray(shape.origin_xyz) + axes.T @ v) for v in vertices]
    spec.voxels = []
    if shape.kind == MESH:
        if not len(spec.link_vertices):
            return spec
        vertices = np.asarray(spec.link_vertices)
        lo = vertices.min(axis=0)
        size = vertices.max(axis=0) - lo
    else:
        size = np.array([_extent_along(spec, unit) for unit in np.eye(3)])
        lo = np.asarray(shape.origin_xyz) - size / 2
    spec.voxel_size = tuple(size * NORMALIZED_VOXEL)
    if not (size > 0.0).all():
        return spec
    count = int(round(1.0 / NORMALIZED_VOXEL))
    reach = math.sqrt(size @ size)
    for i in range(count):
        for j in range(count):
            for k in range(count):
                point = lo + size * NORMALIZED_VOXEL * (0.5 + np.array([i, j, k]))
                if _inside(spec, point, reach, outward):
                    spec.voxels.append(tuple(float(x) for x in point))
    return spec


class FloatingBodies:
    """The floating links of one robot in num_envs environments."""

    def __init__(self, specs, num_envs=1, backend=None):
        self.xp = xp = backend or NumpyBackend()
        self.specs = [s if s.voxels or s.geometric_volume else prepare(s) for s in specs]
        self.num_envs, self.L = num_envs, len(self.specs)
        self.V = V = max([len(s.voxels) for s in self.specs] + [1])
        per = lambda fn: xp.array([float(fn(s)) for s in self.specs])
        flag = lambda fn: xp.bools([bool(fn(s)) for s in self.specs])
        self.voxels = xp.array([[list(s.voxels[i]) if i < len(s.voxels) else [0.0, 0.0, 0.0] for i in range(V)] for s in self.specs])
        self.voxel_valid = xp.bools([[i < len(s.voxels) for i in range(V)] for s in self.specs])
        self.voxel_count = per(lambda s: len(s.voxels))
        self.face = per(lambda s: s.voxel_size[0] * s.voxel_size[1])  # what counts as a voxel's face
        self.geometric_volume = per(lambda s: s.geometric_volume)
        self.density = per(lambda s: s.density)
        self.explicit_volume = per(lambda s: s.explicit_volume)
        self.is_mode = {m: flag(lambda s, m=m: s.mode == m) for m in (FROM_DENSITY, FROM_GEOMETRY, EXPLICIT)}
        self.is_kind = {k: flag(lambda s, k=k: s.shape.kind == k) for k in (BOX, SPHERE, CYLINDER, MESH)}
        self.axes = xp.array([_axes(s.shape.origin_quat).tolist() for s in self.specs])  # (L, 3, 3)
        self.size = xp.array([list(s.shape.size) for s in self.specs])
        self.origin = xp.array([list(s.shape.origin_xyz) for s in self.specs])
        self.mesh_vertices = {l: xp.array(np.asarray(s.link_vertices, dtype=float).reshape(-1, 3)) for l, s in enumerate(self.specs)
                              if s.shape.kind == MESH and len(s.link_vertices)}
        self.hydrodynamic = flag(lambda s: s.hydrodynamic)
        self.drag_areas = xp.array([drag_areas(s) for s in self.specs])  # (L, 3)
        voxels = np.array([[list(s.voxels[i]) if i < len(s.voxels) else [0.0, 0.0, 0.0] for i in range(V)] for s in self.specs])
        middle = voxels.sum(1) / np.maximum([len(s.voxels) for s in self.specs], 1)[:, None]
        self.drag_places = xp.array(middle[:, None, :] + (voxels - middle[:, None, :]) * DRAG_PLACE)  # (L, V, 3), in the link's frame
        self.hydro = {name: per(lambda s, name=name: getattr(s.hydro, name)) for name in (
            "water_density", "air_density", "water_viscosity", "velocity_reference", "c_pd1", "c_pd2", "f_p", "c_sd1", "c_sd2", "f_s",
            "slamming_power", "max_acceleration", "slamming_multiplier", "air_resistance_coefficient")}
        self.enable = {name: flag(lambda s, name=name: getattr(s.hydro, "enable_" + name)) for name in (
            "viscous_resistance", "pressure_drag", "slamming_force", "air_resistance")}
        self.reset()

    def reset(self, env_ids=None):
        """Forget, in the environments given or in all, whether the links are in the water
        and what the water's resistance remembers."""
        xp, B, L, V = self.xp, self.num_envs, self.L, self.V
        fresh = {"in": xp.full_bool((B, L), False), "reached": xp.full_bool((B, L), False),
                 "velocity": xp.zeros((B, L, V, 3)), "submerged": xp.zeros((B, L, V)),
                 "drag_twist": xp.zeros((B, L, 6)), "drag": xp.zeros((B, L, 6)), "drag_known": xp.full_bool((B, L), False)}
        if env_ids is None or not hasattr(self, "state"):
            self.state = fresh
        else:
            for key, value in fresh.items():
                self.state[key][env_ids] = value[env_ids]

    # ---- the shapes ----------------------------------------------------------------------

    def _range_along(self, d):
        """From where to where the shapes reach along unit directions d (B, L, 3) of their
        links' frames, from the links' origins: two (B, L)."""
        xp = self.xp
        box = xp.sum(xp.abs(xp.sum(d[..., None, :] * self.axes, -1)) * self.size, -1)
        along = xp.sum(d * self.axes[:, 2, :], -1)
        cylinder = xp.abs(along) * self.size[:, 1] + 2.0 * self.size[:, 0] * xp.sqrt(xp.maximum(1.0 - along * along, 0.0))
        extent = xp.where(self.is_kind[BOX], box, xp.where(self.is_kind[SPHERE], 2.0 * self.size[:, 0], xp.where(self.is_kind[CYLINDER], cylinder, 0.0)))
        middle = xp.sum(d * self.origin, -1)
        low, high = middle - extent / 2, middle + extent / 2
        if self.mesh_vertices:
            lows, highs = [], []
            for l in range(self.L):
                if l in self.mesh_vertices:
                    s = xp.sum(d[:, l, None, :] * self.mesh_vertices[l], -1)  # (B, vertices)
                    lows.append(xp.amin(s, -1)), highs.append(xp.amax(s, -1))
                else:
                    lows.append(low[:, l]), highs.append(high[:, l])
            low, high = xp.stack(lows, 1), xp.stack(highs, 1)
        return low, high

    def extent_along(self, d):
        low, high = self._range_along(d)
        return high - low

    def bounds(self, link_position, R):
        """The shapes' boxes along the world's axes: their lowest and highest corners, (B, L, 3)."""
        xp = self.xp
        ranges = [self._range_along(R[..., k, :]) for k in range(3)]  # the world's axis k in the link's frame
        return (link_position + xp.stack([r[0] for r in ranges], -1), link_position + xp.stack([r[1] for r in ranges], -1))

    def displaced_volume(self, body_mass):
        """[m3] displaced when all under. body_mass: of each link with all that is fixed to
        it, (L,) or (B, L)."""
        xp = self.xp
        from_density = xp.where(self.density > 0.0, body_mass / (1000.0 * xp.where(self.density > 0.0, self.density, 1.0)), 0.0)
        return xp.where(self.is_mode[EXPLICIT], self.explicit_volume, xp.where(self.is_mode[FROM_GEOMETRY], self.geometric_volume, from_density))

    # ---- in the water or not -------------------------------------------------------------

    def presence(self, reaches, lowest, level):
        """Whether each link is in the water, as a trigger about the water
        would tell: in it as long as the link's shape reaches into
        the water's box; having left the box, still in it unless at that moment its lowest
        point was more than 0.1 m above the water. All (B, L)."""
        xp, st = self.xp, self.state
        st["in"] = xp.where(reaches, True, xp.where(st["reached"] & (lowest > level + 0.1), False, st["in"]))
        st["reached"] = reaches | xp.full_bool((self.num_envs, self.L), False)
        return st["in"]

    def in_water(self, link_position, R, water, time=0.0):
        """presence() of the links where they are: (B, L)."""
        lowest, highest = self.bounds(link_position, R)
        level, _ = _sample(self.xp, water, link_position, time)
        reaches = water.reaches(lowest, highest) if isinstance(water, WaterSurface) else ~(lowest[..., 2] > water)
        return self.presence(reaches, lowest[..., 2], level)

    # ---- buoyancy ------------------------------------------------------------------------

    def _voxels(self, link_position, R, water, time):
        xp = self.xp
        points = link_position[:, :, None, :] + xp.sum(R[:, :, None, :, :] * self.voxels[:, :, None, :], -1)
        height = self.extent_along(R[..., 2, :]) * NORMALIZED_VOXEL  # how high a voxel stands in the world
        level, normal = _sample(xp, water, points, time)
        standing = height > 0.0
        safe = xp.where(standing, height, 1.0)[..., None]
        under = xp.clip((level - points[..., 2] + safe / 2) / safe, 0.0, 1.0)
        return points, under, normal, standing

    def compute(self, body_mass, link_position, R, water, time=0.0, water_density=1000.0, gravity=9.81):
        """ArticulationFloatingObject.FixedUpdate: where the voxels are in the world
        (B, L, V, 3), the force at each [N] (upwards, leaning towards the water's normal
        where the voxel is partly out), and the share of each link under water (B, L).

        water: a WaterSurface, or the height of level water. time: the simulation's [s], a
        number or (B, 1, 1). water_density in kg/m3, gravity in m/s2 (positive).
        """
        xp = self.xp
        with xp.errstate():
            points, under, n, standing = self._voxels(link_position, R, water, time)
            count = xp.where(self.voxel_count > 0.0, self.voxel_count, 1.0)
            each = (water_density * self.displaced_volume(body_mass) * gravity / count + xp.zeros((self.num_envs, self.L)))[..., None]
            live = self.voxel_valid & standing[..., None]
            under = xp.where(live, under, 0.0)
            lean = xp.sqrt(n[..., 0] ** 2 + n[..., 1] ** 2)
            leaning = (under > 0.0) & (lean > 1e-12)
            angle = xp.atan2(lean, n[..., 2]) * (1.0 - under)
            sideways = xp.where(leaning, each * under * xp.sin(angle) / xp.where(leaning, lean, 1.0), 0.0)
            forces = xp.stack([sideways * n[..., 0], sideways * n[..., 1], xp.where(leaning, each * under * xp.cos(angle), each * under)], -1)
            return points, forces, xp.sum(under, -1) / count

    # ---- the water's resistance ----------------------------------------------------------

    def hydrodynamics(self, body_mass, link_position, R, centre_of_mass, velocity, angular_velocity, water, time=0.0, dt=0.02,
                      in_water=None, wind=(0.0, 0.0, 0.0), current=(0.0, 0.0, 0.0)):
        """HydrodynamicFloatingObject.FixedUpdate without the buoyancy, from one evaluation
        (every 0.02 s) to the next: the force and the torque about the
        centre of mass given, (B, L, 3) each. Nothing for a link that is not 'hydrodynamic'.

        body_mass, centre_of_mass, velocity (of that centre) and angular_velocity: of the
        link with all that is fixed to it, in the world. in_water: presence()'s word (all in
        without). wind, current: the air's and the water's own velocity, (3,) or (B, 3) - a
        voxel under water meets the water as it moves against the current, one above it the
        air against the wind.
        """
        xp, st, p = self.xp, self.state, self.hydro
        B, L = self.num_envs, self.L
        with xp.errstate():
            wind = xp.zeros((B, 1, 3)) + xp.array(wind).reshape((-1, 1, 3))
            current = xp.zeros((B, 1, 3)) + xp.array(current).reshape((-1, 1, 3))
            points, under, n, standing = self._voxels(link_position, R, water, time)
            active = self.hydrodynamic & standing & (self.voxel_count > 0.0)
            if in_water is not None:
                active = active & in_water
            # The friction coefficient of the ITTC 1957 line, by the body's speed and its
            # longer side across the water.
            speed = xp.sqrt(xp.sum((velocity - current) ** 2, -1))
            across = xp.maximum(self.extent_along(R[..., 0, :]), self.extent_along(R[..., 1, :]))
            reynolds = speed * across / p["water_viscosity"]
            turbulent = (speed >= 0.001) & (across >= 0.001) & (reynolds >= 1.0)
            cf = xp.where(turbulent, 0.075 / (xp.log10(xp.where(turbulent, reynolds, 10.0)) - 2.0) ** 2, 0.0)[..., None]
            v = lambda x: x[..., None]  # (L,) or (B, L) -> over the voxels
            area = v(self.face)
            arm = points - centre_of_mass[:, :, None, :]
            swing = xp.cross(angular_velocity[:, :, None, :], arm)
            wet = under > 0.0
            fluid = xp.where(wet[..., None], current[:, :, None, :], wind[:, :, None, :])
            moving = velocity[:, :, None, :] + swing - fluid
            pace2 = xp.sum(moving * moving, -1)
            pace = xp.sqrt(pace2)
            safe_pace = xp.where(pace > 0.0, pace, 1.0)
            fast = pace2 > 0.0001
            rising = xp.sum(moving * n, -1)
            cos_theta = xp.where(pace > 0.0, rising / safe_pace, 0.0)  # against the water's normal
            # Against the moving along the water's surface, by the whole speed.
            level = moving - rising[..., None] * n
            along = xp.sqrt(xp.sum(level * level, -1))
            friction = 0.5 * v(p["water_density"]) * pace2 * area * cf * under
            force = xp.where((wet & fast & v(self.enable["viscous_resistance"]) & (along > 0.0))[..., None],
                             -level * (friction / xp.where(along > 0.0, along, 1.0))[..., None], 0.0)
            # Rising: pressure, pushing down. Sinking (or level): suction, pushing up.
            ratio = pace / v(p["velocity_reference"])
            up = cos_theta > 0.0
            pressure = -(v(p["c_pd1"]) * ratio + v(p["c_pd2"]) * ratio * ratio) * area * xp.where(up, cos_theta, 1.0) ** v(p["f_p"])
            suction = (v(p["c_sd1"]) * ratio + v(p["c_sd2"]) * ratio * ratio) * area * xp.where(up, 1.0, xp.abs(cos_theta)) ** v(p["f_s"])
            size = xp.where(up, pressure, suction)
            force = force + xp.where((wet & fast & v(self.enable["pressure_drag"]) & xp.isfinite(size))[..., None], (size * under)[..., None] * n, 0.0)
            # Going under while rising against the water: against the moving, by how hard
            # the voxel is being sped up.
            if dt > 0.0:
                acceleration = xp.sqrt(xp.sum((moving - st["velocity"]) ** 2, -1)) / dt
                volume = v(xp.where(self.geometric_volume > 0.0, self.geometric_volume, 1.0))
                stop = v(body_mass + xp.zeros((B, L))) * pace * (2.0 * area / volume)
                share = xp.clip(acceleration / v(p["max_acceleration"]), 0.0, 1.0) ** v(p["slamming_power"]) * cos_theta * v(p["slamming_multiplier"])
                slam = moving * (-stop * share / safe_pace)[..., None]
                slamming = wet & v(self.enable["slamming_force"]) & up & (under > st["submerged"]) & xp.isfinite(xp.sum(slam, -1))
                force = force + xp.where(slamming[..., None], slam, 0.0)
            # What is above the water meets the air.
            air = moving * (-0.5 * v(p["air_density"]) * pace * area * v(p["air_resistance_coefficient"]))[..., None]
            force = xp.where(wet[..., None], force, xp.where((fast & v(self.enable["air_resistance"]))[..., None], air, 0.0))
            live = (self.voxel_valid & active[..., None] & xp.isfinite(xp.sum(force, -1)))[..., None]
            force = xp.where(live, force, 0.0)
            remembered = (self.voxel_valid & active[..., None])
            st["velocity"] = xp.where(remembered[..., None], moving, st["velocity"])
            st["submerged"] = xp.where(remembered, under, st["submerged"])
            return xp.sum(force, 2), xp.sum(xp.cross(arm, force), 2)

    def form_drag(self, body_mass, inertia, link_position, R, centre_of_mass, velocity, angular_velocity, water, time=0.0, dt=0.0,
                  water_density=1000.0, current=(0.0, 0.0, 0.0)):
        """The drag of the shape's form in the water: 1/2 rho cd A |u| u against the motion u
        through the water, A the area the shape shows that motion. Taken for each voxel's part
        of the shape as far as it is under, with the motion that part has (so a body that
        turns is held as well) and where it is. The force and the torque about the centre of
        mass given, (B, L, 3) each.

        body_mass, inertia ((B, L, 3, 3), about the centre of mass, in the world),
        centre_of_mass, velocity (of that centre) and angular_velocity: of the link with all
        that is fixed to it. dt: the step it is for [s], to be called every step then: the
        drag is that of the motion the body has at the step's end, under the drag and all
        else that acts on it (which is seen from how the motion changed over the last step) -
        a light body is stopped by the water within a step, and no further. 0: that of the
        motion as it is. current: the water's own velocity, (3,) or (B, 3).
        """
        xp, st = self.xp, self.state
        B, L = self.num_envs, self.L
        with xp.errstate():
            current = xp.zeros((B, 1, 3)) + xp.array(current).reshape((-1, 1, 3))
            _, under, _, standing = self._voxels(link_position, R, water, time)
            under = xp.where(self.voxel_valid & standing[..., None], under, 0.0)
            count = xp.where(self.voxel_count > 0.0, self.voxel_count, 1.0)[..., None]
            place = link_position[:, :, None, :] + xp.sum(R[:, :, None, :, :] * self.drag_places[:, :, None, :], -1)
            arm = place - centre_of_mass[:, :, None, :]
            through = velocity - current
            moving = through[:, :, None, :] + xp.cross(angular_velocity[:, :, None, :], arm)
            pace = xp.sqrt(xp.sum(moving * moving, -1))
            heading = moving / xp.where(pace > 0.0, pace, 1.0)[..., None]
            in_link = xp.sum(R[:, :, None, :, :] * heading[..., :, None], -2)  # along the link's axes
            own = xp.abs(xp.sum(self.axes[:, None, :, :] * in_link[..., None, :], -1))  # along the shape's
            a = self.drag_areas[:, None, :]
            kind = lambda k: self.is_kind[k][..., None]
            shown = xp.where(kind(BOX), xp.sum(own * a, -1),
                             xp.where(kind(CYLINDER), xp.sqrt(own[..., 0] ** 2 + own[..., 1] ** 2) * a[..., 0] + own[..., 2] * a[..., 2],
                                      xp.sqrt(xp.sum((own * a) ** 2, -1))))
            hold = 0.5 * water_density * shown / count * under * pace  # [N s/m] of each part
            hold = xp.where(xp.isfinite(hold), hold, 0.0)
            # What the parts hold of the body's motion (its velocity and its turning): K.
            eye = xp.array(np.eye(3))
            h = hold[..., None]
            first = xp.sum(h * arm, 2)
            x, y, z, o = first[..., 0], first[..., 1], first[..., 2], first[..., 0] * 0.0
            skew = xp.stack([xp.stack([o, -z, y], -1), xp.stack([z, o, -x], -1), xp.stack([-y, x, o], -1)], -2)
            K = xp.zeros((B, L, 6, 6))
            K[..., :3, :3] = eye * xp.sum(hold, -1)[..., None, None]
            K[..., :3, 3:] = -skew
            K[..., 3:, :3] = skew
            K[..., 3:, 3:] = xp.sum(h[..., None] * (xp.sum(arm * arm, -1)[..., None, None] * eye - arm[..., :, None] * arm[..., None, :]), 2)
            twist = xp.stack([through[..., k] for k in range(3)] + [angular_velocity[..., k] for k in range(3)], -1)
            mass = body_mass + xp.zeros((B, L))
            free = (mass > 0.0) & (inertia[..., 0, 0] > 0.0) & (inertia[..., 1, 1] > 0.0) & (inertia[..., 2, 2] > 0.0) & (dt > 0.0)
            if dt > 0.0:
                M = xp.zeros((B, L, 6, 6))
                M[..., :3, :3] = eye * xp.where(free, mass, 1.0)[..., None, None]
                M[..., 3:, 3:] = xp.where(free[..., None, None], inertia, eye)
                gained = (M @ (twist - st["drag_twist"])[..., None])[..., 0] / dt
                others = xp.where(st["drag_known"][..., None], gained - st["drag"], 0.0)
                ahead = xp.solve(M + dt * K, (M @ twist[..., None])[..., 0] + dt * others)
                twist_then = xp.where((free & xp.isfinite(xp.sum(ahead, -1)))[..., None], ahead, twist)
            else:
                twist_then = twist
            wrench = -(K @ twist_then[..., None])[..., 0]
            st["drag_twist"], st["drag"], st["drag_known"] = twist, wrench, free
            return wrench[..., 0:3], wrench[..., 3:6]



def _sample(xp, water, points, time):
    if isinstance(water, WaterSurface):
        return water.at(points, time)
    zeros = points[..., 0] * 0.0
    return zeros + water, xp.stack([zeros, zeros, zeros + 1.0], -1)
