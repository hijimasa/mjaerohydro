"""The water's pressure summed over the skin of a floating shape - its buoyancy, where that
acts and how it rights the shape - against numbers worked out by hand."""
import math

import numpy as np
import pytest

from mjaerohydro import FROM_GEOMETRY
from mjaerohydro.buoyancy import BOX, CYLINDER, MESH, SPHERE, BuoyancySpec, FloatingBodies, Shape, hull
from mjaerohydro.water import Extent, WaterSurface, Waves

LIFT = 1000.0 * 9.81  # of a cubic metre of water [N]


def about_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def about_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def pushed(backend, kind, size, z, attitude=None, water=0.0, time=0.0, **shape):
    xp = backend
    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=kind, size=size, **shape), mode=FROM_GEOMETRY)], backend=backend)
    R = xp.array((np.eye(3) if attitude is None else attitude)[None, None])
    force, torque, under = bodies.buoyancy(xp.array([1.0]), xp.array([[[0.0, 0.0, z]]]), R, water, time)
    return xp.to_numpy(force)[0, 0], xp.to_numpy(torque)[0, 0], float(xp.to_numpy(under)[0, 0])


def test_a_box_is_pushed_by_the_water_it_displaces_at_any_attitude(backend):
    # 2 x 1 x 0.5, its middle at the water's level: half under however it is turned, pushed
    # straight up, and not sideways.
    for attitude in (np.eye(3), about_x(0.3), about_x(1.2) @ about_y(0.7), about_y(2.5) @ about_x(-0.4)):
        force, _, under = pushed(backend, BOX, (2.0, 1.0, 0.5), 0.0, attitude)
        np.testing.assert_allclose(force, [0.0, 0.0, 0.5 * LIFT], atol=1e-8)
        assert abs(under - 0.5) < 1e-12
    # A cube on its corner, the corner 0.3 under: a pyramid of 0.3^3 sqrt 3 / 2.
    diagonal = np.array([1.0, 1.0, 1.0]) / math.sqrt(3)
    turn = np.cross(diagonal, [0.0, 0.0, -1.0])
    angle = math.asin(np.linalg.norm(turn))
    k = turn / np.linalg.norm(turn)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    corner = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K  # the cube's diagonal straight down
    force, torque, _ = pushed(backend, BOX, (1.0, 1.0, 1.0), math.sqrt(3) / 2 - 0.3, corner)
    np.testing.assert_allclose(force, [0.0, 0.0, LIFT * 0.3 ** 3 * math.sqrt(3) / 2], atol=1e-8)
    np.testing.assert_allclose(torque, [0.0, 0.0, 0.0], atol=1e-8)


def test_a_heeled_box_is_righted_as_a_wall_sided_ship(backend):
    # 2 x 1 x 0.5, half under, heeled by 0.3 rad about its length: the middle of the water it
    # displaces is B^2 / (12 T) = 1/3 m under its metacentre and 1/8 m under its own middle,
    # and the lever is sin a (GM + BM tan^2 a / 2) (the wall-sided formula, right until the
    # deck's edge goes under at tan a = 0.5).
    for angle in (0.01, 0.1, 0.3, -0.3, 0.45):
        force, torque, _ = pushed(backend, BOX, (2.0, 1.0, 0.5), 0.0, about_x(angle))
        lever = math.sin(angle) * (1 / 3 - 1 / 8 + math.tan(angle) ** 2 / 6)
        np.testing.assert_allclose(torque, [-0.5 * LIFT * lever, 0.0, 0.0], atol=1e-8)
    # About its beam, the same with 2^2 / (12 x 0.25) = 4/3 m (the deck's edge at tan a = 0.25).
    force, torque, _ = pushed(backend, BOX, (2.0, 1.0, 0.5), 0.0, about_y(0.2))
    lever = math.sin(0.2) * (4 / 3 - 1 / 8 + math.tan(0.2) ** 2 * 2 / 3)
    np.testing.assert_allclose(torque, [0.0, -0.5 * LIFT * lever, 0.0], atol=1e-8)


def test_a_sphere_and_a_cylinder(backend):
    # A sphere of 0.5 m, 0.3 m of it under: the cap pi h^2 (3 r - h) / 3. (In 320 triangles.)
    force, torque, _ = pushed(backend, SPHERE, (0.5, 0.0, 0.0), 0.2)
    assert abs(force[2] / (LIFT * math.pi * 0.09 * 1.2 / 3) - 1) < 1e-3 and np.abs(force[:2]).max() < 1e-8 and np.abs(torque).max() < 1e-8
    force, _, under = pushed(backend, SPHERE, (0.5, 0.0, 0.0), -2.0)
    assert abs(force[2] / (LIFT * 4 / 3 * math.pi * 0.125) - 1) < 1e-12 and abs(under - 1) < 1e-12
    # A cylinder of 0.5 m, 2 m long, lying, its axis 0.2 m under: the segment of its circle
    # under water (r^2 acos(-d / r) + d sqrt(r^2 - d^2)) times its length. (In 32 sides.)
    force, _, _ = pushed(backend, CYLINDER, (0.5, 2.0, 0.0), -0.2, about_x(math.pi / 2))
    segment = 0.25 * math.acos(-0.2 / 0.5) + 0.2 * math.sqrt(0.25 - 0.04)
    assert abs(force[2] / (LIFT * segment * 2.0) - 1) < 3e-3
    # Standing, 0.7 m of it under.
    force, _, _ = pushed(backend, CYLINDER, (0.5, 2.0, 0.0), 0.3)
    assert abs(force[2] / (LIFT * math.pi * 0.25 * 0.7) - 1) < 1e-12


def test_a_mesh_by_its_own_triangles(backend):
    # A wedge: a hull with a keel, 2 m long, 1 m wide at the deck, 0.5 m deep, its deck at
    # the water's level - half of the box about it.
    corners = [(-1.0, -0.5, 0.0), (-1.0, 0.5, 0.0), (-1.0, 0.0, -0.5), (1.0, -0.5, 0.0), (1.0, 0.5, 0.0), (1.0, 0.0, -0.5)]
    faces = [(0, 1, 2), (3, 5, 4), (0, 3, 4), (0, 4, 1), (0, 2, 5), (0, 5, 3), (1, 4, 5), (1, 5, 2)]
    force, torque, under = pushed(backend, MESH, (1.0, 1.0, 1.0), 0.0, vertices=corners, triangles=faces)
    np.testing.assert_allclose(force, [0.0, 0.0, LIFT * 0.5], atol=1e-8)
    assert abs(under - 1.0) < 1e-12
    # 0.2 m higher: what is under is like the whole, 0.6 of it in depth and width.
    force, torque, under = pushed(backend, MESH, (1.0, 1.0, 1.0), 0.2, vertices=corners, triangles=faces)
    np.testing.assert_allclose(force, [0.0, 0.0, LIFT * 0.5 * 0.36], atol=1e-8)
    np.testing.assert_allclose(torque, [0.0, 0.0, 0.0], atol=1e-8)
    # Given inside out, it is the same.
    force, _, _ = pushed(backend, MESH, (1.0, 1.0, 1.0), 0.2, vertices=corners, triangles=[f[::-1] for f in faces])
    np.testing.assert_allclose(force, [0.0, 0.0, LIFT * 0.5 * 0.36], atol=1e-8)


def test_the_skins(backend):
    volume = lambda triangles: float(np.sum(np.einsum("ti,ti->t", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])))) / 6
    spec = lambda kind, size, **more: BuoyancySpec(shape=Shape(kind=kind, size=size, **more))
    assert abs(volume(hull(spec(BOX, (0.4, 0.2, 0.1)))) - 0.008) < 1e-15 and len(hull(spec(BOX, (0.4, 0.2, 0.1)))) == 12
    assert abs(volume(hull(spec(SPHERE, (0.5, 0.0, 0.0)))) - 4 / 3 * math.pi * 0.125) < 1e-12
    assert abs(volume(hull(spec(CYLINDER, (0.5, 2.0, 0.0)))) - math.pi * 0.5) < 1e-12
    # Off the link's middle and turned: the same volume, about the place given.
    moved = hull(spec(BOX, (0.4, 0.2, 0.1), origin_xyz=(1.0, 2.0, 3.0), origin_quat=(math.cos(0.4), 0.0, math.sin(0.4), 0.0)))
    assert abs(volume(moved) - 0.008) < 1e-12
    np.testing.assert_allclose(moved.reshape(-1, 3).mean(axis=0), [1.0, 2.0, 3.0], atol=1e-12)


def test_water_that_slopes_pushes_down_the_slope(backend):
    # Waves 1 m high over a box of 0.2 m, all under: it is pushed by the weight of the water
    # it displaces times the slope of the water's surface over it.
    water = WaterSurface(0.0, Waves(enabled=True, height=1.0), Extent(bounded=False), backend=backend)
    xp = backend
    here = xp.array([[[3.0, 2.0, -4.0]]])
    step = 1e-3
    at = lambda dx, dy: float(xp.to_numpy(water.at(xp.array([[[3.0 + dx, 2.0 + dy, 0.0]]]), xp.array([[0.0]]))[0])[0, 0])
    slope = np.array([(at(step, 0) - at(-step, 0)) / (2 * step), (at(0, step) - at(0, -step)) / (2 * step)])
    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=BOX, size=(0.2, 0.2, 0.2)), mode=FROM_GEOMETRY)], backend=backend)
    force, _, _ = bodies.buoyancy(xp.array([1.0]), here, xp.array(np.eye(3)[None, None]), water, xp.array([[[0.0]]]))
    force = xp.to_numpy(force)[0, 0]
    assert abs(force[2] / (LIFT * 0.008) - 1) < 1e-9
    assert np.abs(slope).max() > 1e-3
    np.testing.assert_allclose(force[:2], -LIFT * 0.008 * slope, rtol=0.05, atol=1e-3)


def test_many_environments_and_shapes_at_once(backend):
    xp, n = backend, 500
    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=BOX, size=(2.0, 1.0, 0.5)), mode=FROM_GEOMETRY),
                             BuoyancySpec(shape=Shape(kind=SPHERE, size=(0.5, 0.0, 0.0)), mode=FROM_GEOMETRY)], num_envs=n, backend=backend)
    z = np.linspace(-1.0, 1.0, n)
    position = np.zeros((n, 2, 3))
    position[..., 2] = z[:, None]
    R = xp.array(np.broadcast_to(np.eye(3), (n, 2, 3, 3)).copy())
    force, _, under = bodies.buoyancy(xp.array([1.0, 1.0]), xp.array(position), R, 0.0)
    np.testing.assert_allclose(xp.to_numpy(under)[:, 0], np.clip(0.5 - z / 0.5, 0.0, 1.0), atol=1e-12)
    h = np.clip(0.5 - z, 0.0, 1.0)
    np.testing.assert_allclose(xp.to_numpy(force)[:, 1, 2], LIFT * math.pi * h * h * (1.5 - h) / 3, rtol=2e-3, atol=2.0)
