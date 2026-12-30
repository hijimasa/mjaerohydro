"""Buoyancy and the water's resistance on floating bodies, for any number
of environments at once (see NOTICE for where the models come from).

A link's collision shape is pushed by the water's pressure on its skin, summed over what of
the skin is under water (buoyancy): the weight of the water displaced, through the middle of
it. For what the water does to a moving body the shape is cut into (up to) eight voxels
(after ArticulationFloatingObject of NaughtyWaterBuoyancy). As it moves it meets the water's
pressure on its faces and takes water along, and what of it is above the water meets the air
(resistance). A 'hydrodynamic' link also meets the water's friction on its wetted skin
(friction).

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
# Where the drag of a voxel's part of the body is taken: further out than the voxel's middle
# (a quarter of the shape's size from the shape's), where the drag of a body that turns, which
# goes with the cube of the distance from the middle, sums as over the whole of it: at
# 1 / (2 cbrt 4) of the size.
DRAG_PLACE = 2.0 ** (1.0 / 3.0)
# The directions of a wake's waves that are summed, and how far towards square to the course:
# sec theta = cosh u, u up to WAKE_REACH (beyond it the waves are too short to matter).
WAKE_DIRECTIONS, WAKE_REACH = 96, 4.0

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
    """What the water's friction and the air on what is above the water go by."""

    air_density: float = 1.225  # [kg/m3]
    water_viscosity: float = 0.000001  # [m2/s]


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


def _ball(divisions=2):
    """A ball of radius 1 in triangles: an icosahedron, each triangle cut in four as often as said."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    points = [np.array(v, dtype=float) / math.sqrt(1.0 + t * t) for v in (
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    triangles = [[points[i] for i in f] for f in faces]
    for _ in range(divisions):
        finer = []
        for a, b, c in triangles:
            ab, bc, ca = ((a + b) / np.linalg.norm(a + b), (b + c) / np.linalg.norm(b + c), (c + a) / np.linalg.norm(c + a))
            finer += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        triangles = finer
    return np.array(triangles)


def hull(spec: BuoyancySpec):
    """The shape's skin as triangles in the link's frame, their corners counted so that
    they face outwards: (T, 3, 3). A box in 12 and a mesh in its own are the shape itself; a
    sphere (320) and a cylinder (32 sides) are made as large as holds the shape's volume."""
    shape, axes = spec.shape, _axes(spec.shape.origin_quat)
    if shape.kind == BOX:
        x, y, z = (abs(v) / 2.0 for v in shape.size[:3])
        c = np.array([(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
        own = np.array([[c[i] for i in f] for f in faces])
    elif shape.kind == SPHERE:
        own = _ball() * abs(shape.size[0])
    elif shape.kind == CYLINDER:
        sides, r, h = 32, abs(shape.size[0]), abs(shape.size[1]) / 2.0
        ring = [np.array([r * math.cos(2 * math.pi * i / sides), r * math.sin(2 * math.pi * i / sides), 0.0]) for i in range(sides)]
        up, down, own = np.array([0.0, 0.0, h]), np.array([0.0, 0.0, -h]), []
        for i in range(sides):
            a, b = ring[i], ring[(i + 1) % sides]
            own += [[a + down, b + down, b + up], [a + down, b + up, a + up], [up, a + up, b + up], [down, b + down, a + down]]
        own = np.array(own)
    else:
        vertices = np.asarray(shape.vertices, dtype=float).reshape(-1, 3)
        own = np.array([[vertices[i] for i in t] for t in shape.triangles]).reshape(-1, 3, 3)
    if not len(own):
        return np.zeros((0, 3, 3))
    six = float(np.sum(np.einsum("ti,ti->t", own[:, 0], np.cross(own[:, 1], own[:, 2]))))
    if six < 0.0:  # facing inwards
        own, six = own[:, ::-1], -six
    if shape.kind in (SPHERE, CYLINDER) and six > 0.0:
        exact = 4.0 / 3.0 * math.pi * abs(shape.size[0]) ** 3 if shape.kind == SPHERE else math.pi * shape.size[0] ** 2 * abs(shape.size[1])
        grow = (exact / (six / 6.0)) ** (1.0 / 3.0 if shape.kind == SPHERE else 0.5)
        own = own * (np.array([grow, grow, grow if shape.kind == SPHERE else 1.0]))
    return np.asarray(shape.origin_xyz) + own @ axes


def _corners(triangles):
    """The corners of triangles (T, 3, 3), each once, (N, 3), and which three of them each
    triangle is, (T, 3)."""
    found, corners, picks = {}, [], []
    for corner in np.asarray(triangles, dtype=float).reshape(-1, 3):
        key = tuple(corner.tolist())
        if key not in found:
            found[key] = len(corners)
            corners.append(corner)
        picks.append(found[key])
    return np.array(corners).reshape(-1, 3), np.array(picks, dtype=np.int64).reshape(-1, 3)


def skin_areas(spec: BuoyancySpec):
    """The skin of the shape that a motion along it rubs, as three pairs of faces square to
    the shape's axes [m2]: (3,). A box's faces as they are; a cylinder's ends, and its side as
    two pairs (right for a motion along it; a sixth too much across); a sphere's by what its
    friction sums to (3 pi / 16 of its skin, as two pairs); a mesh's triangles by how they
    face."""
    shape = spec.shape
    if shape.kind == BOX:
        x, y, z = (abs(v) for v in shape.size[:3])
        return [2.0 * y * z, 2.0 * x * z, 2.0 * x * y]
    if shape.kind == SPHERE:
        return [4.0 * math.pi * shape.size[0] ** 2 * 3.0 * math.pi / 32.0] * 3
    if shape.kind == CYLINDER:
        side = math.pi * abs(shape.size[0] * shape.size[1])
        return [side, side, 2.0 * math.pi * shape.size[0] ** 2]
    vertices = np.asarray(shape.vertices, dtype=float).reshape(-1, 3)
    facing = np.zeros(3)
    for t in shape.triangles:
        facing += 0.5 * np.abs(np.cross(vertices[t[1]] - vertices[t[0]], vertices[t[2]] - vertices[t[0]]))
    return [float(a) for a in facing]


def water_taken_along(spec: BuoyancySpec):
    """The volume of water the shape takes along as it speeds up along each of its own axes
    [m3], all under: (3,). The shape's own volume times the factors of the ellipsoid of its
    lengths (Lamb, Hydrodynamics, art. 114: 1/2 for a sphere, 1 across a long cylinder)."""
    shape = spec.shape
    if shape.kind == BOX:
        half = [abs(v) / 2.0 for v in shape.size[:3]]
    elif shape.kind == SPHERE:
        half = [abs(shape.size[0])] * 3
    elif shape.kind == CYLINDER:
        half = [abs(shape.size[0]), abs(shape.size[0]), abs(shape.size[1]) / 2.0]
    else:
        vertices = np.asarray(shape.vertices, dtype=float).reshape(-1, 3)
        half = list((vertices.max(axis=0) - vertices.min(axis=0)) / 2.0) if len(vertices) else [0.0] * 3
    volume = spec.geometric_volume or prepare(BuoyancySpec(shape=shape)).geometric_volume
    if min(half) <= 0.0:
        return [0.0, 0.0, 0.0]
    a = np.asarray(half) / max(half)
    edges = np.exp(np.linspace(math.log(1e-16), math.log(1e12), 200001))  # lambda, from (next to) 0 to (next to) infinity
    lam, d_lam = np.sqrt(edges[1:] * edges[:-1]), edges[1:] - edges[:-1]
    root = np.sqrt((a[0] ** 2 + lam) * (a[1] ** 2 + lam) * (a[2] ** 2 + lam))
    taken = []
    for i in range(3):
        alpha = a[0] * a[1] * a[2] * float(np.sum(d_lam / ((a[i] ** 2 + lam) * root)))
        taken.append(volume * alpha / (2.0 - alpha))
    return taken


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
        self.geometric_volume = per(lambda s: s.geometric_volume)
        self.density = per(lambda s: s.density)
        self.explicit_volume = per(lambda s: s.explicit_volume)
        self.is_mode = {m: flag(lambda s, m=m: s.mode == m) for m in (FROM_DENSITY, FROM_GEOMETRY, EXPLICIT)}
        self.is_kind = {k: flag(lambda s, k=k: s.shape.kind == k) for k in (BOX, SPHERE, CYLINDER, MESH)}
        self.axes = xp.array([_axes(s.shape.origin_quat).tolist() for s in self.specs])  # (L, 3, 3): the shapes' axes in the link's frame, as rows
        self.axes_as_columns = xp.array([_axes(s.shape.origin_quat).T.tolist() for s in self.specs])
        self.size = xp.array([list(s.shape.size) for s in self.specs])
        self.origin = xp.array([list(s.shape.origin_xyz) for s in self.specs])
        self.mesh_vertices = {l: xp.array(np.asarray(s.link_vertices, dtype=float).reshape(-1, 3)) for l, s in enumerate(self.specs)
                              if s.shape.kind == MESH and len(s.link_vertices)}
        self.hydrodynamic = flag(lambda s: s.hydrodynamic)
        self.drag_areas = xp.array([drag_areas(s) for s in self.specs])  # (L, 3)
        self.skin = xp.array([skin_areas(s) for s in self.specs])  # (L, 3)
        # The skins: each corner once, (L, N, 3) in the link's frame; which three of them a
        # triangle is (as places in all the corners of all the shapes, (L T 3,)); and half the
        # triangles' cross products - their areas, outwards - (L, T, 3).
        hulls = [hull(s) for s in self.specs]
        self.T = T = max([len(h) for h in hulls] + [1])
        corners, picks = zip(*[_corners(h) for h in hulls])
        N = max([len(c) for c in corners] + [1])
        self.hull_corners = xp.array(np.array([np.concatenate([c, np.zeros((N - len(c), 3))]) for c in corners]))
        self.hull_pick = xp.index(np.concatenate([np.concatenate([p, np.zeros((T - len(p), 3), dtype=np.int64)]).ravel() + l * N for l, p in enumerate(picks)]))
        self.hull_areas = xp.array(np.array([np.concatenate([0.5 * np.cross(h[:, 1] - h[:, 0], h[:, 2] - h[:, 0]), np.zeros((T - len(h), 3))]) for h in hulls]))
        self.hull_volume = xp.array([float(np.sum(np.einsum("ti,ti->t", h[:, 0], np.cross(h[:, 1], h[:, 2])))) / 6.0 if len(h) else 0.0 for h in hulls])
        pairs = [(i, j) for i in range(V) for j in range(i + 1, V)]  # each two voxels once
        self.patch_pairs = (xp.index([i for i, _ in pairs]), xp.index([j for _, j in pairs]))
        self.voxel_size = xp.array([list(s.voxel_size) for s in self.specs])  # (L, 3), along the link's axes
        u = (np.arange(WAKE_DIRECTIONS) + 0.5) * WAKE_REACH / WAKE_DIRECTIONS  # the wake's directions, sec theta = cosh u
        self.wake_cosh, self.wake_sinh, self.wake_weight = xp.array(np.cosh(u)), xp.array(np.sinh(u)), xp.array(np.full(len(u), WAKE_REACH / WAKE_DIRECTIONS))
        self.taken_along = xp.array([water_taken_along(s) for s in self.specs])  # (L, 3)
        voxels = np.array([[list(s.voxels[i]) if i < len(s.voxels) else [0.0, 0.0, 0.0] for i in range(V)] for s in self.specs])
        middle = voxels.sum(1) / np.maximum([len(s.voxels) for s in self.specs], 1)[:, None]
        self.drag_places = xp.array(middle[:, None, :] + (voxels - middle[:, None, :]) * DRAG_PLACE)  # (L, V, 3), in the link's frame
        self.hydro = {name: per(lambda s, name=name: getattr(s.hydro, name)) for name in ("air_density", "water_viscosity")}
        self.reset()

    def reset(self, env_ids=None):
        """Forget, in the environments given or in all, whether the links are in the water
        and what the water's resistance remembers."""
        xp, B, L, V = self.xp, self.num_envs, self.L, self.V
        fresh = {"in": xp.full_bool((B, L), False), "reached": xp.full_bool((B, L), False),
                 "taken": xp.zeros((B, L, 6, 6)), "share": xp.zeros((B, L)),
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

    def in_water(self, link_position, R, water, time=0.0, wet=None):
        """presence() of the links where they are: (B, L). wet: wetting() of this step, if it
        has been worked out already."""
        lowest, highest = (wet.lowest, wet.highest) if wet else self.bounds(link_position, R)
        level, _ = _sample(self.xp, water, link_position, time)
        reaches = water.reaches(lowest, highest) if isinstance(water, WaterSurface) else ~(lowest[..., 2] > water)
        return self.presence(reaches, lowest[..., 2], level)

    # ---- the shapes where they are, this step ---------------------------------------------

    def wetting(self, link_position, R, water, time=0.0, wave_motion=True):
        """Where the shapes are and how far under, worked out once a step for all that
        follows: a Wetting. water: a WaterSurface, or the height of level water. time: the
        simulation's [s], a number or (B, 1, 1). wave_motion: with the water's own motion
        in waves, where the water has one (trains of waves); False: as if it stood still."""
        xp = self.xp
        wet = Wetting()
        wet.position, wet.R = link_position, R
        ranges = [self._range_along(R[..., k, :]) for k in range(3)]  # the world's axis k in the link's frame
        wet.lowest = link_position + xp.stack([r[0] for r in ranges], -1)
        wet.highest = link_position + xp.stack([r[1] for r in ranges], -1)
        wet.extent = xp.stack([r[1] - r[0] for r in ranges], -1)  # of the shapes along the world's axes
        wet.tall = wet.extent[..., 2]
        wet.height = wet.tall * NORMALIZED_VOXEL  # how high a voxel stands in the world
        wet.points = link_position[:, :, None, :] + xp.sum(R[:, :, None, :, :] * self.voxels[:, :, None, :], -1)
        wet.level, _ = _sample(xp, water, wet.points, time)
        wet.standing = wet.height > 0.0
        safe = xp.where(wet.standing, wet.height, 1.0)[..., None]
        wet.safe_height = safe
        under = xp.clip((wet.level - wet.points[..., 2] + safe / 2) / safe, 0.0, 1.0)
        wet.under = xp.where(self.voxel_valid & wet.standing[..., None], under, 0.0)  # of each voxel, (B, L, V)
        wet.count = xp.where(self.voxel_count > 0.0, self.voxel_count, 1.0)
        # The shape's axes in the world, as columns; and as rows.
        wet.axes = R @ self.axes_as_columns
        wet.axes_back = _transposed(xp, wet.axes)
        wet.stream, wet.flowing, wet.quickening = None, None, None
        if wave_motion and _moves(water):
            wet.stream, quickening = water.motion(wet.points, time)
            total = xp.sum(wet.under, -1)
            middle = lambda x: xp.sum(x * wet.under[..., None], 2) / xp.where(total > 0.0, total, 1.0)[..., None]
            wet.flowing, wet.quickening = middle(wet.stream), middle(quickening)
        return wet

    def _parts(self, wet, centre_of_mass, through, angular_velocity):
        """The eight parts of each shape that the water's and the air's resistance go by:
        where they are from the centre of mass, and how they move, (B, L, V, 3) each."""
        xp = self.xp
        place = wet.position[:, :, None, :] + xp.sum(wet.R[:, :, None, :, :] * self.drag_places[:, :, None, :], -1)
        arm = place - centre_of_mass[:, :, None, :]
        return arm, through[:, :, None, :] + xp.cross(angular_velocity[:, :, None, :], arm)

    def _everywhere(self, xp, velocity):
        """A velocity of the water or the air, (3,) or (B, 3), as (B, 1, 3)."""
        return xp.zeros((self.num_envs, 1, 3)) + xp.array(velocity).reshape((-1, 1, 3))

    # ---- buoyancy ------------------------------------------------------------------------

    def buoyancy(self, body_mass, link_position, R, water, time=0.0, water_density=1000.0, gravity=9.81, about=None, wave_motion=True):
        """The water's pressure on the shape's skin, rho g times the depth, summed over the
        skin that is under: the force, the torque about the point 'about' (the link's origin
        without), (B, L, 3) each, and the share of the shape's volume that is under, (B, L).

        The skin is the shape's triangles (hull()), and the sum over each is exact for water
        whose depth goes evenly over it: the triangle is cut where the water's surface
        crosses it. On level water that is, for a box and a mesh, the weight of the water
        displaced, straight up through the middle of it, at any attitude - and so are the
        waterplane and how the body rights itself. Where the water's surface slopes (a wave)
        the same sum pushes the body down the slope, by rho g V times the slope.

        The force is that of the shape's own volume, times what the link is to displace
        (displaced_volume()) against it. water: a WaterSurface, or the height of level water.
        time: the simulation's [s], a number or (B, 1, 1).

        Under trains of waves (Wave, sea()) the pressure is the water's own: what a wave adds
        to it fades with the depth, by e^(k z), so that a body far under is not moved by the
        waves over it (WaterSurface.head()). Summed over the skin, this is the force the
        waves have on a body that is in their way without changing them (Froude and Krylov).
        wave_motion=False: the depth under the surface straight above, as for other waves.
        """
        xp = self.xp
        B, L, T, N = self.num_envs, self.L, self.T, self.hull_corners.shape[1]
        with xp.errstate():
            origin = link_position if about is None else about
            # The skin's corners, each once: where they are (from 'about') and how deep.
            turned = xp.sum(R[:, :, None, :, :] * self.hull_corners[:, :, None, :], -1)
            from_origin = turned + (link_position - origin)[:, :, None, :]
            if wave_motion and _moves(water):
                depths = water.head(link_position[:, :, None, :] + turned, time)
            else:
                level, _ = _sample(xp, water, link_position[:, :, None, :] + turned, time)
                depths = level - (link_position[:, :, None, 2] + turned[..., 2])
            # ... and the triangles of them.
            p = from_origin.reshape((B, L * N, 3))[:, self.hull_pick].reshape((B, L, T, 3, 3))
            depth = depths.reshape((B, L * N))[:, self.hull_pick].reshape((B, L, T, 3))
            area_vector = xp.sum(R[:, :, None, :, :] * self.hull_areas[:, :, None, :], -1)  # outwards
            # The triangle as a whole, by the depth with its sign ...
            total = xp.sum(depth, -1)
            pushed = total / 3.0  # the integral of the depth over the triangle, against its area
            where = (total[..., None] * xp.sum(p, -2) + xp.sum(depth[..., None] * p, -2)) / 12.0  # and of the depth times the place
            # ... and the corner that is on the other side of the water's surface than the
            # other two: the small triangle it cuts off, by the depth from the surface.
            under = depth > 0.0
            number = xp.sum(xp.where(under, 1.0, 0.0), -1)
            one, two = number == 1.0, number == 2.0
            sign = xp.where(one, 1.0, -1.0)
            cut_push, cut_where = 0.0, 0.0
            for i in range(3):
                j, k = (i + 1) % 3, (i + 2) % 3
                odd = (one & under[..., i]) | (two & ~under[..., i])
                a, b, c = sign * depth[..., i], sign * depth[..., j], sign * depth[..., k]
                to_b = a / xp.where(odd & (a - b > 0.0), a - b, 1.0)
                to_c = a / xp.where(odd & (a - c > 0.0), a - c, 1.0)
                share = xp.where(odd, to_b * to_c, 0.0)  # of the triangle's area
                met_b = p[..., i, :] + to_b[..., None] * (p[..., j, :] - p[..., i, :])
                met_c = p[..., i, :] + to_c[..., None] * (p[..., k, :] - p[..., i, :])
                cut_push = cut_push + share * a / 3.0
                cut_where = cut_where + (share * a / 12.0)[..., None] * (2.0 * p[..., i, :] + met_b + met_c)
            whole, cut = number >= 2.0, one | two
            push = xp.where(whole, pushed, 0.0) + xp.where(cut, cut_push, 0.0)
            place = xp.where(whole[..., None], where, 0.0) + xp.where(cut[..., None], cut_where, 0.0)
            volume = xp.where(self.hull_volume > 0.0, self.hull_volume, 1.0)
            scale = (water_density * gravity * self.displaced_volume(body_mass) / volume + xp.zeros((B, L)))[..., None]
            force = -xp.sum(area_vector * push[..., None], 2) * scale
            torque = -xp.sum(xp.cross(place, area_vector), 2) * scale
            # The volume under: of the depth's own push, straight up.
            return force, torque, xp.clip(-xp.sum(area_vector[..., 2] * push, -1) / volume, 0.0, 1.0)

    # ---- the water's resistance, held from one working out to the next ----------------------

    def friction(self, link_position, R, centre_of_mass, velocity, angular_velocity, water, time=0.0, in_water=None,
                 water_density=1000.0, current=(0.0, 0.0, 0.0), wet=None):
        """The friction of the water on the wetted skin of the 'hydrodynamic' links:
        1/2 rho cf S |u_t| u_t on each pair of faces of area S (both faces), against what of
        the motion through the water is along them, u_t. Taken for each voxel's part of the
        shape as far as it is under, with the motion that part has. cf by the Reynolds number
        of the body's speed and its length along its motion: the ITTC 1957 line,
        0.075 / (log10 Re - 2)^2, above 1e6, Blasius's laminar 1.328 / sqrt Re below 1e5, and
        from the one to the other between. The force and the torque about the centre of mass
        given, (B, L, 3) each.

        in_water: presence()'s word (all in without). current: the water's own velocity,
        (3,) or (B, 3). wet: wetting() of this step, if it has been worked out already.
        """
        xp = self.xp
        with xp.errstate():
            wet = wet or self.wetting(link_position, R, water, time)
            active = self.hydrodynamic & wet.standing & (self.voxel_count > 0.0)
            if in_water is not None:
                active = active & in_water
            share = xp.where(active[..., None], wet.under, 0.0) / wet.count[..., None]
            through = velocity - self._everywhere(xp, current)
            arm, moving = self._parts(wet, centre_of_mass, through, angular_velocity)
            if wet.stream is not None:  # through the water as it moves in the waves
                moving = moving - wet.stream
            # The Reynolds number: by the speed of the shape's parts (so one that only turns
            # has one too) and the shape's length along its motion (its longest, if it has none).
            speed = xp.sqrt(xp.sum(through * through, -1))
            going = speed > 0.0
            ahead = xp.sum(R * (through / xp.where(going, speed, 1.0)[..., None])[..., :, None], -2)
            longest = xp.maximum(xp.maximum(wet.extent[..., 0], wet.extent[..., 1]), wet.extent[..., 2])
            length = xp.where(going, self.extent_along(xp.where(going[..., None], ahead, R[..., 0, :])), longest)
            parts = xp.sqrt(xp.sum(xp.where(self.voxel_valid[..., None], moving * moving, 0.0), (-2, -1)) / wet.count)
            reynolds = xp.maximum(parts * length / self.hydro["water_viscosity"], 1e-9)
            turbulent = 0.075 / (xp.log10(xp.maximum(reynolds, 1e5)) - 2.0) ** 2
            laminar = 1.328 / xp.sqrt(reynolds)
            cf = laminar + (turbulent - laminar) * xp.clip(xp.log10(reynolds) - 5.0, 0.0, 1.0)
            own = xp.sum(wet.axes[:, :, None, :, :] * moving[..., :, None], -2)  # the motion along the shape's axes
            force = xp.zeros((self.num_envs, self.L, self.V, 3))
            for i in range(3):  # the faces square to the shape's axis i
                along = xp.stack([own[..., k] * (0.0 if k == i else 1.0) for k in range(3)], -1)
                pace = xp.sqrt(xp.sum(along * along, -1))
                force = force - along * (0.5 * water_density * (cf * self.skin[..., i])[..., None] * share * pace)[..., None]
            force = xp.sum(wet.axes[:, :, None, :, :] * force[..., None, :], -1)
            force = xp.where(xp.isfinite(xp.sum(force, -1))[..., None], force, 0.0)
            return xp.sum(force, 2), xp.sum(xp.cross(arm, force), 2)

    def wave_resistance(self, link_position, R, centre_of_mass, velocity, water, time=0.0, in_water=None, water_density=1000.0,
                        gravity=9.81, current=(0.0, 0.0, 0.0), limit=True, wet=None):
        """The resistance of the waves a body makes as it goes along: the force and the
        torque about the centre of mass, (B, L, 3) each.

        A body going steadily at U leaves a wake of waves that stand still to it: of all
        directions theta to its course, with the numbers k = k0 sec^2 theta, k0 = g / U^2.
        What they carry away is its resistance (Havelock; for a thin ship this is Michell's
        integral):
            R = rho k0^2 U^2 / (2 pi) x the integral over theta of |P|^2 sec^3 theta,
            P = i cos theta (1 + c) x the sum over the body's volume of
                e^(k z + i k (x cos theta + y sin theta)) k dV,
        z down from the water's surface, x along the course; c is the water the body takes
        along its course, against its own volume (a blunt body pushes the water aside as a
        body of 1 + c of its volume would: a sphere far under is exactly its doublet so).
        The volume is the shape's voxels as far as they are under, each a box. The waves of
        the bow and of the stern meet, which makes the humps and hollows over the speed.

        limit: no more than the water's surface can carry. That integral is the linear
        theory's, which lets the waves be as high as the body's bluntness asks: at a blunt
        bow four times the height U^2 / (2 g) that water meeting the body at U can rise to
        at all (Bernoulli); what would be higher breaks. A wave of that height, as wide as
        the body is across its course (W), takes 1/4 rho g (U^2 / 2 g)^2 W, and the bow and
        the stern make one each: the resistance is at most rho U^4 W / (8 g). A slender hull
        stays below that and keeps the integral's value. (Past it the true value is near the
        limit, not known better: breaking waves take their share too.)

        For a steady course: a body that speeds up or turns has, for the time, the wake of
        the speed it has. velocity: of the centre of mass. in_water: presence()'s word.
        wet: wetting() of this step, if it has been worked out already.
        """
        xp = self.xp
        with xp.errstate():
            wet = wet or self.wetting(link_position, R, water, time)
            points = wet.points
            live = wet.under > 0.0
            if in_water is not None:
                live = live & in_water[..., None]
            through = velocity - self._everywhere(xp, current)
            if wet.flowing is not None:  # through the water as it moves in the waves
                through = through - wet.flowing
            flat = xp.stack([through[..., 0], through[..., 1], through[..., 0] * 0.0], -1)
            U = xp.sqrt(xp.sum(flat * flat, -1))
            going = (U > 1e-3) & (gravity > 0.0)
            safe_U = xp.where(going, U, 1.0)
            e = flat / safe_U[..., None]  # the course, and what is square to it
            n = xp.stack([-e[..., 1], e[..., 0], e[..., 0] * 0.0], -1)
            k0 = gravity / (safe_U * safe_U)
            # Each voxel: a box of the link's axes; how far it reaches along the course and across.
            reach = lambda d: 0.5 * xp.sum(xp.abs(xp.sum(R * d[..., :, None], -2)) * self.voxel_size, -1)
            half_x, half_y = reach(e)[..., None, None], reach(n)[..., None, None]
            column = xp.where(live, (self.geometric_volume / wet.count)[..., None] / wet.safe_height, 0.0)[..., None]  # [m2], seen from above
            sunk = wet.level - points[..., 2]
            top = xp.maximum(sunk - wet.safe_height / 2, 0.0)[..., None]  # how far under the voxel begins
            bottom = xp.maximum(sunk + wet.safe_height / 2, 0.0)[..., None]  # and ends
            out = points - link_position[:, :, None, :]
            x, y = xp.sum(out * e[:, :, None, :], -1)[..., None], xp.sum(out * n[:, :, None, :], -1)[..., None]
            # theta by u, sec theta = cosh u: the integral of |P|^2 sec^3 over theta is that of
            # |sum|^2 over u, on both sides of the course.
            kx = k0[..., None, None] * self.wake_cosh  # k cos theta
            ky = kx * self.wake_sinh  # k sin theta
            k = kx * self.wake_cosh
            sinc = lambda v: xp.sin(v) / xp.where(xp.abs(v) > 1e-9, v, 1.0) + xp.where(xp.abs(v) > 1e-9, 0.0, 1.0)
            across = column * (xp.exp(-k * top) - xp.exp(-k * bottom)) * sinc(kx * half_x) * sinc(ky * half_y)
            total = 0.0
            for side in (1.0, -1.0):
                phase = kx * x + side * ky * y
                total = total + xp.sum(across * xp.cos(phase), 2) ** 2 + xp.sum(across * xp.sin(phase), 2) ** 2
            integral = xp.sum(total * self.wake_weight, -1)
            # The water taken along the course, against the shape's volume.
            along = xp.sum(wet.axes * e[..., :, None], -2)  # the course along the shape's axes
            volume = xp.where(self.geometric_volume > 0.0, self.geometric_volume, 1.0)
            pushed = 1.0 + xp.sum(along * along * self.taken_along, -1) / volume
            size = water_density * k0 * k0 * U * U / (2.0 * math.pi) * pushed * pushed * integral
            size = xp.where(going & xp.isfinite(size), size, 0.0)
            if limit:
                far, reached = 1e30, y[..., 0]  # across the course
                width = (xp.amax(xp.where(live, reached + half_y[..., 0], -far), -1) - xp.amin(xp.where(live, reached - half_y[..., 0], far), -1))
                width = xp.where(xp.sum(xp.where(live, 1.0, 0.0), -1) > 0.0, width, 0.0)
                size = xp.minimum(size, water_density * U ** 4 * width / (8.0 * gravity if gravity > 0.0 else 1.0))
            force = -e * size[..., None]
            weight = xp.where(live, wet.under, 0.0)
            share = xp.sum(weight, -1)
            middle = xp.sum(points * weight[..., None], 2) / xp.where(share > 0.0, share, 1.0)[..., None]
            return force, xp.cross(middle - centre_of_mass, force)

    # ---- what the fluids hold of a body's motion, every step ------------------------------

    def _met(self, xp, own):
        """What of a motion along the shape's axes, (B, L, V, 3), each pair of faces meets
        square: a box and a mesh along their three axes, a cylinder along its axis and
        across it, a sphere against the motion."""
        pace = xp.sqrt(xp.sum(own * own, -1))[..., None] + own * 0.0
        across = xp.sqrt(own[..., 0] ** 2 + own[..., 1] ** 2)
        return xp.where(self.is_kind[SPHERE][..., None, None], pace,
                        xp.where(self.is_kind[CYLINDER][..., None, None], xp.stack([across, across, xp.abs(own[..., 2])], -1), xp.abs(own)))

    def _held(self, xp, wet, hold, reads, flow=None):
        """What the parts hold of the body's velocity and turning, K (B, L, 6, 6): each part
        holds 'hold' [N s/m] along each of the shape's axes, (B, L, V, 3), of the motion it
        has, which 'reads' gives from the body's, (B, L, V, 3, 6). With flow, the fluid's
        own motion at the parts, (B, L, V, 3): also what that pushes the body with, (B, L, 6)."""
        along = (wet.axes[:, :, None, :, :] * hold[..., None, :]) @ wet.axes_back[:, :, None, :, :]  # in the world, (B, L, V, 3, 3)
        K = xp.sum(_transposed(xp, reads) @ (along @ reads), 2)
        if flow is None:
            return K
        return K, xp.sum(_transposed(xp, reads) @ (along @ flow[..., None]), 2)[..., 0]

    def pressure(self, wet, centre_of_mass, through, angular_velocity, water_density, blown, air=True):
        """The pressure of the water and of the air on the shape's faces as it moves: on
        each pair of faces 1/2 rho cd A |u_n| u_n against u_n, what of the motion through the
        fluid is square to them, and along their normal. Taken for each voxel's part of the
        shape - in the water as far as it is under, in the air as far as it is not - with the
        motion that part has and where it is. Given as what the water and the air hold of
        the body's velocity (through the water) and turning, two K of (B, L, 6, 6), and what
        the air - and the water, where it moves in waves (wet.stream) - pushes with on a
        body at rest in the water, (B, L, 6): the force and the torque about the centre of
        mass are push - (K_water + K_air) (velocity, turning).

        blown: the air's motion through the water, (B, 1, 3). air=False: the water alone.
        """
        xp = self.xp
        arm, moving = self._parts(wet, centre_of_mass, through, angular_velocity)
        reads = xp.zeros(tuple(arm.shape[:-1]) + (3, 6))  # a part's motion from the body's: v + w x arm
        for k in range(3):
            reads[..., k, k] = 1.0
        reads[..., 0, 4], reads[..., 0, 5] = arm[..., 2], -arm[..., 1]
        reads[..., 1, 3], reads[..., 1, 5] = -arm[..., 2], arm[..., 0]
        reads[..., 2, 3], reads[..., 2, 4] = arm[..., 1], -arm[..., 0]
        areas = self.drag_areas[:, None, :]
        share = (wet.under / wet.count[..., None])[..., None]
        dry = (xp.where(self.voxel_valid & wet.standing[..., None], 1.0 - wet.under, 0.0) / wet.count[..., None])[..., None]
        sound = lambda hold: xp.where(xp.isfinite(hold), hold, 0.0)
        in_water = moving if wet.stream is None else moving - wet.stream
        own = xp.sum(wet.axes[:, :, None, :, :] * in_water[..., :, None], -2)
        K_water = self._held(xp, wet, sound(0.5 * water_density * areas * self._met(xp, own) * share), reads, wet.stream)
        if wet.stream is not None:
            K_water, carried = K_water
        else:
            carried = K_water[..., 0] * 0.0
        if not air:
            return K_water, K_water * 0.0, carried
        in_air = xp.sum(wet.axes[:, :, None, :, :] * (moving - blown[:, :, None, :])[..., :, None], -2)
        K_air = self._held(xp, wet, sound(0.5 * self.hydro["air_density"][:, None, None] * areas * self._met(xp, in_air) * dry), reads)
        push = (K_air[..., :, :3] @ (blown + xp.zeros((self.num_envs, self.L, 3)))[..., None])[..., 0]
        return K_water, K_air, push + carried

    def water_taken(self, wet, centre_of_mass, water_density):
        """The water the shapes take along (their added mass) as an inertia about the centre
        of mass, (B, L, 6, 6): as much as water_taken_along() says along each of the shape's
        axes, by the share of the shape that is under, at the middle of what is under. And
        that share, (B, L)."""
        xp = self.xp
        share = xp.sum(wet.under, -1) / wet.count
        middle = xp.sum(wet.points * wet.under[..., None], 2) / xp.where(share > 0.0, share * wet.count, 1.0)[..., None]
        at = _crossing(xp, middle - centre_of_mass)
        A = (wet.axes * (water_density * self.taken_along * share[..., None])[..., None, :]) @ wet.axes_back
        taken = xp.zeros((self.num_envs, self.L, 6, 6))
        taken[..., :3, :3] = A
        taken[..., :3, 3:] = -(A @ at)
        taken[..., 3:, :3] = at @ A
        taken[..., 3:, 3:] = -(at @ A @ at)
        return taken, share

    def wave_making(self, wet, mass, inertia, taken, centre_of_mass, water_density, gravity):
        """What the waves a body makes hold of its motion: K, (B, L, 6, 6), on its velocity
        and its turning about its centre of mass (the force and torque are -K times those).

        A body that heaves, rolls or pitches on the water sends out waves, and they carry its
        motion's energy away. How much follows from the force the same waves would put on
        the body (Haskind): for a wave of number k, the weight of the water over its
        waterplane, rho g a at each patch of it, weaker by e^(-k T) at its draught T, and
        summed with the wave's phase from patch to patch. For a motion of frequency w that
        gives the damping
            b = 1/2 rho w k e^(-2 k T) sum over the patches v, w of a_v f_v a_w f_w J0(k r_vw),
        f being what the motion moves a patch up by (1 heaving, its distance from the axis
        rolling and pitching), r the distance between two patches, and k = w^2 / g. Of a small
        body in long waves this is rho w^3 A^2 / (2 g) heaving and rho w k^3 I^2 / 4 rolling.
        The frequency is the one the body swings at by itself in each of the three motions,
        by the water's push back on it and its inertia with the water it takes along. The
        patches of the waterplane are the voxels the water's surface is in.

        Not in this: the waves of a body that goes to and fro, and waves on anything else -
        the water's surface does not show them. (Of one that goes along: wave_resistance.)
        wet: wetting(). taken: water_taken().
        """
        xp = self.xp
        B, L = self.num_envs, self.L
        points, under, count, R = wet.points, wet.under, wet.count, wet.R
        volume = self.displaced_volume(mass) + xp.zeros((B, L))
        cut = (under > 0.0) & (under < 1.0)
        patch = xp.where(cut, (volume / count / xp.where(wet.height > 0.0, wet.height, 1.0))[..., None], 0.0)  # [m2] each
        area = xp.sum(patch, -1)
        middle = xp.sum(points * patch[..., None], 2) / xp.where(area > 0.0, area, 1.0)[..., None]
        # Two level axes: along the link's x as far as that is level, and square to it.
        level = xp.stack([R[..., 0, 0], R[..., 1, 0], R[..., 0, 0] * 0.0], -1)
        length = xp.sqrt(xp.sum(level * level, -1))
        fallback = xp.stack([length * 0.0 + 1.0, length * 0.0, length * 0.0], -1)
        e1 = xp.where((length > 1e-6)[..., None], level / xp.where(length > 1e-6, length, 1.0)[..., None], fallback)
        e2 = xp.stack([-e1[..., 1], e1[..., 0], e1[..., 0] * 0.0], -1)
        up = xp.stack([e1[..., 0] * 0.0, e1[..., 0] * 0.0, e1[..., 0] * 0.0 + 1.0], -1)
        # (Each patch is taken further out than its middle, at Gauss's two places of the
        # waterplane's width, so that the patches have the waterplane's own second moment.)
        out = (points - middle[:, :, None, :]) * (2.0 / math.sqrt(3.0))
        xi, eta = xp.sum(out * e1[:, :, None, :], -1), xp.sum(out * e2[:, :, None, :], -1)
        # Each two patches once: how far apart.
        one, other = self.patch_pairs
        apart = xp.sqrt((xi[..., one] - xi[..., other]) ** 2 + (eta[..., one] - eta[..., other]) ** 2)
        # What holds the body where it floats, and what it has to be moved: the frequencies.
        share = xp.sum(under, -1) / count
        draught = share * wet.tall
        floating = xp.sum(points[..., 2] * under, -1) / xp.where(share > 0.0, share * count, 1.0)  # where the buoyancy is
        righting = volume * share * (floating - centre_of_mass[..., 2])
        with_water = inertia + taken[..., 3:, 3:]
        about = lambda e: xp.sum(e * xp.sum(with_water * e[..., None, :], -1), -1)
        modes = [  # what a patch goes up by, what pushes back [m2, m4], and what is moved
            (xi * 0.0 + 1.0, area, mass + taken[..., 2, 2]),
            (eta, xp.sum(patch * eta * eta, -1) + righting, about(e1)),
            (-xi, xp.sum(patch * xi * xi, -1) + righting, about(e2))]
        zero = e1 * 0.0
        lever = xp.cross(middle - centre_of_mass, up)
        reads = [xp.stack([up[..., k] for k in range(3)] + [lever[..., k] for k in range(3)], -1),  # the motion each is of
                 xp.stack([zero[..., k] for k in range(3)] + [e1[..., k] for k in range(3)], -1),
                 xp.stack([zero[..., k] for k in range(3)] + [e2[..., k] for k in range(3)], -1)]
        K = xp.zeros((B, L, 6, 6))
        for (shape, stiffness, moved), read in zip(modes, reads):
            swinging = (stiffness > 0.0) & (moved > 0.0) & (area > 0.0)
            w = xp.sqrt(xp.where(swinging, water_density * gravity * stiffness / xp.where(moved > 0.0, moved, 1.0), 0.0))
            k = w * w / gravity
            lifted = patch * shape
            summed = xp.sum(lifted * lifted, -1) + 2.0 * xp.sum(lifted[..., one] * lifted[..., other] * bessel_j0(xp, k[..., None] * apart), -1)
            b = 0.5 * water_density * w * k * xp.exp(-2.0 * k * draught) * xp.maximum(summed, 0.0)
            b = xp.where(swinging & xp.isfinite(b), b, 0.0)
            K = K + b[..., None, None] * read[..., :, None] * read[..., None, :]
        return K

    def resistance(self, body_mass, inertia, link_position, R, centre_of_mass, velocity, angular_velocity, water, time=0.0, dt=0.0,
                   water_density=1000.0, current=(0.0, 0.0, 0.0), others=None, wind=(0.0, 0.0, 0.0), gravity=9.81, wet=None, wave_making=True, air=True):
        """What the water and the air do to a shape that moves: the force and the torque
        about the centre of mass, (B, L, 3) each. In it:

        - the pressure on its faces, of the water on what is under and of the air (which
          has the velocity wind) on what is not: pressure();
        - the water it takes along, its added mass: water_taken(). The body gives it its own
          motion: it holds back as the body speeds up, -m_a u', and as more of the body goes
          under, -m_a' u - the slam of a body that hits the water, which leaves it at
          m / (m + m_a) of its speed. Coming out, it leaves that water with the motion it
          gave it (the water does not push it out);
        - the waves it makes as it heaves, rolls and pitches on the water: wave_making().

        All of them go by the body's motion, and are those of the motion it has at the
        step's end, under them and all else that acts on it (which is seen from how the
        motion changed over the last step): a light body is stopped by the water within a
        step, and no further. For that, dt: the step [s], and this is to be called every
        step. With dt = 0 it is the pressure alone, of the motion as it is.

        body_mass, inertia ((B, L, 3, 3), about the centre of mass, in the world),
        centre_of_mass, velocity (of that centre) and angular_velocity: of the link with all
        that is fixed to it. current, wind: (3,) or (B, 3). others: all else that acts on
        the body as far as it is known (its weight, the buoyancy), force and torque about the
        centre of mass, (B, L, 6) - for the first step, when it cannot yet be seen from the
        motion. wet: wetting() of this step, if it has been worked out already.
        wave_making, air: False leaves the waves it makes, the air's pressure out.
        """
        xp, st = self.xp, self.state
        B, L = self.num_envs, self.L
        with xp.errstate():
            wet = wet or self.wetting(link_position, R, water, time)
            current = self._everywhere(xp, current)
            through = velocity - current
            K_water, K_air, push = self.pressure(wet, centre_of_mass, through, angular_velocity, water_density, self._everywhere(xp, wind) - current, air)
            K = K_water + K_air
            twist = xp.stack([through[..., k] for k in range(3)] + [angular_velocity[..., k] for k in range(3)], -1)
            mass = body_mass + xp.zeros((B, L))
            free = (mass > 0.0) & (inertia[..., 0, 0] > 0.0) & (inertia[..., 1, 1] > 0.0) & (inertia[..., 2, 2] > 0.0) & (dt > 0.0)
            if dt > 0.0:
                eye = xp.array(np.eye(3))
                M = xp.zeros((B, L, 6, 6))
                M[..., :3, :3] = eye * xp.where(free, mass, 1.0)[..., None, None]
                M[..., 3:, 3:] = xp.where(free[..., None, None], inertia, eye)
                # All else that acts on the body, from how its motion changed under the last wrench.
                gained = (M @ (twist - st["drag_twist"])[..., None])[..., 0] / dt
                others = xp.where(st["drag_known"][..., None], gained - st["drag"], 0.0 if others is None else others)
                taken, share = self.water_taken(wet, centre_of_mass, water_density)
                if wave_making and gravity > 0.0:
                    making = self.wave_making(wet, mass, inertia, taken, centre_of_mass, water_density, gravity)
                    K = K + making
                    if wet.flowing is not None:  # a body that goes up and down with the water makes no waves
                        push = push + (making[..., :, :3] @ wet.flowing[..., None])[..., 0]
                # (Going deeper, the water newly taken along is given the body's motion; coming out, none is given back.)
                before = xp.where((st["drag_known"] & (share >= st["share"]))[..., None, None], st["taken"], taken)
                if wet.flowing is not None:
                    # The water taken along is that of the waves: it has their motion before the body takes it, and
                    # quickens as they do - the body is held to the water as it moves, not to water at rest.
                    then = wet.flowing + dt * wet.quickening
                    push = push + ((taken[..., :, :3] @ then[..., None])[..., 0] - (before[..., :, :3] @ wet.flowing[..., None])[..., 0]) / dt
                had = ((M + before) @ twist[..., None])[..., 0]
                ahead = xp.solve(M + taken + dt * K, had + dt * (others + push))
                twist_then = xp.where((free & xp.isfinite(xp.sum(ahead, -1)))[..., None], ahead, twist)
                given = ((taken @ twist_then[..., None])[..., 0] - (before @ twist[..., None])[..., 0]) / dt
                st["taken"], st["share"] = taken, share
            else:
                twist_then, given = twist, 0.0
            wrench = push - (K @ twist_then[..., None])[..., 0] - given
            wrench = xp.where(xp.isfinite(xp.sum(wrench, -1))[..., None], wrench, 0.0)
            st["drag_twist"], st["drag"], st["drag_known"] = twist, wrench, free
            return wrench[..., 0:3], wrench[..., 3:6]


class Wetting:
    """Where a robot's floating shapes are at a step and how far under (wetting()):
    position, R: as given; lowest, highest: the corners of the shapes' boxes along the
    world's axes, extent: their sizes, (B, L, 3); tall: how high a shape stands, height: a
    voxel of it, (B, L); points: the voxels' middles, (B, L, V, 3); level: the water's
    height there, under: how far each is under (0 to 1; 0 for what is no voxel), (B, L, V);
    count: the voxels of a shape, (L,); axes, axes_back: the shape's axes in the world as
    columns and as rows, (B, L, 3, 3); stream: the water's own velocity at the voxels in
    waves, (B, L, V, 3), flowing and quickening: its velocity and acceleration in the
    middle of what is under, (B, L, 3) - or None, where the water has no motion of its own."""


def _transposed(xp, a):
    """The last two axes of 'a' changed over."""
    return xp.stack([a[..., k, :] for k in range(a.shape[-2])], -1)


def _crossing(xp, r):
    """The matrix that crosses with r: (..., 3, 3) of r (..., 3)."""
    zero = r[..., 0] * 0.0
    return xp.stack([xp.stack([zero, -r[..., 2], r[..., 1]], -1), xp.stack([r[..., 2], zero, -r[..., 0]], -1),
                     xp.stack([-r[..., 1], r[..., 0], zero], -1)], -2)


def bessel_j0(xp, x):
    """J0 of x >= 0 (Abramowitz and Stegun 9.4.1 and 9.4.3, to 5e-8)."""
    t = (xp.minimum(x, 3.0) / 3.0) ** 2
    small = 1.0 + t * (-2.2499997 + t * (1.2656208 + t * (-0.3163866 + t * (0.0444479 + t * (-0.0039444 + t * 0.00021)))))
    big = xp.maximum(x, 3.0)
    u = 3.0 / big
    f = 0.79788456 + u * (-0.00000077 + u * (-0.0055274 + u * (-0.00009512 + u * (0.00137237 + u * (-0.00072805 + u * 0.00014476)))))
    theta = big - 0.78539816 + u * (-0.04166397 + u * (-0.00003954 + u * (0.00262573 + u * (-0.00054125 + u * (-0.00029333 + u * 0.00013558)))))
    return xp.where(x <= 3.0, small, f * xp.cos(theta) / xp.sqrt(big))


def _moves(water):
    """Whether the water's own motion is known (trains of waves)."""
    return isinstance(water, WaterSurface) and water.moves


def _sample(xp, water, points, time):
    if isinstance(water, WaterSurface):
        return water.at(points, time)
    zeros = points[..., 0] * 0.0
    return zeros + water, xp.stack([zeros, zeros, zeros + 1.0], -1)
