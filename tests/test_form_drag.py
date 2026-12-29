"""The water's pressure on a floating shape that moves through it, 1/2 rho cd A |u_n| u_n on each
pair of faces by what of the motion is square to them, and the water it takes along (which
makes the slam of what hits the water), against numbers worked out by hand."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from mjaerohydro import Float  # noqa: E402
from mjaerohydro.buoyancy import (BOX, CYLINDER, MESH, SPHERE, BuoyancySpec, FloatingBodies, Shape, drag_areas, skin_areas,  # noqa: E402
                                  water_taken_along)
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402
from mjaerohydro.water import Extent, WaterSurface, Waves  # noqa: E402

LEVEL = WaterSurface(0.0, Waves(enabled=False), Extent(bounded=False))


def body(geom='type="box" size="0.1 0.1 0.1"', mass=4.0, inertia="0.03 0.03 0.03", dt=0.002):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="{dt}"/><worldbody><body name="b"><freejoint/>
<inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia}"/>
<geom name="hull" {geom} contype="0" conaffinity="0"/></body></worldbody></mujoco>''')


def run(model, density, seconds, z=-5.0, qvel=None, **more):
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=density, **more)], water=LEVEL)
    data = mujoco.MjData(model)
    data.qpos[2] = z
    if qvel is not None:
        data.qvel[:] = qvel
    mujoco.mj_forward(model, data)
    for _ in range(int(round(seconds / model.opt.timestep))):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        assert np.isfinite(data.qvel).all()
    return data


def test_the_areas_a_shape_shows():
    spec = lambda kind, size, **more: BuoyancySpec(shape=Shape(kind=kind, size=size, **more))
    np.testing.assert_allclose(drag_areas(spec(BOX, (0.4, 0.2, 0.1))), np.array([0.02, 0.04, 0.08]) * 1.05)
    np.testing.assert_allclose(drag_areas(spec(SPHERE, (0.1, 0.0, 0.0))), [0.47 * math.pi * 0.01] * 3)
    np.testing.assert_allclose(drag_areas(spec(CYLINDER, (0.1, 0.5, 0.0))), [1.17 * 0.1, 1.17 * 0.1, 0.82 * math.pi * 0.01])
    # A box 0.4 x 0.2 x 0.1 as a mesh shows what the box shows.
    corners = [(x, y, z) for x in (0.0, 0.4) for y in (0.0, 0.2) for z in (0.0, 0.1)]
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    np.testing.assert_allclose(drag_areas(spec(MESH, (1.0, 1.0, 1.0), vertices=corners, triangles=faces)), [0.02, 0.04, 0.08])
    one = BuoyancySpec(shape=Shape(kind=BOX, size=(0.4, 0.2, 0.1)), drag_coefficient=0.3)
    np.testing.assert_allclose(drag_areas(one), np.array([0.02, 0.04, 0.08]) * 0.3)


@pytest.mark.parametrize("dt", [0.002, 0.01])
def test_a_cube_sinks_at_the_speed_its_drag_meets_its_weight_at(dt):
    # 4 kg of twice the water's density: 19.62 N down against 1/2 1000 1.05 0.04 v2.
    data = run(body(dt=dt), 2.0, 8.0)
    assert abs(data.qvel[2] + math.sqrt(19.62 / 21.0)) < 1e-9


@pytest.mark.parametrize("geom, k", [
    ('type="sphere" size="0.1"', 0.5 * 1000 * 0.47 * math.pi * 0.01),
    ('type="cylinder" size="0.1 0.25"', 0.5 * 1000 * 0.82 * math.pi * 0.01),  # along its axis
    ('type="cylinder" size="0.1 0.25" euler="90 0 0"', 0.5 * 1000 * 1.17 * 0.1),  # across it
])
def test_a_ball_and_a_drum_sink_by_the_areas_they_show(geom, k):
    data = run(body(geom), 2.0, 8.0, z=-3.0)
    assert abs(data.qvel[2] + math.sqrt(19.62 / k)) < 1e-6


def test_a_drag_coefficient_of_ones_own():
    data = run(body(), 2.0, 8.0, drag_coefficient=0.3)
    assert abs(data.qvel[2] + math.sqrt(19.62 / (0.5 * 1000 * 0.3 * 0.04))) < 1e-6


def test_a_body_left_to_itself_slows_as_the_square_of_its_speed():
    # Neither floating nor sinking, at 2 m/s: v = v0 / (1 + k v0 t / m), k = 21, m its 4 kg
    # and the 4 kg of water it takes along.
    data = run(body(), 1.0, 2.0, qvel=[2.0, 0, 0, 0, 0, 0])
    assert abs(data.qvel[0] - 2.0 / (1 + 21 * 2.0 * 2.0 / 8)) < 1e-9
    # Going aslant, a box 0.4 x 0.2 x 0.1 is held along each axis by the faces square to it:
    # more across (0.04 m2) than along (0.02 m2), so it turns towards its length.
    # (It takes 1.01 kg of water along its length and 3.19 kg across.)
    data = run(body('type="box" size="0.2 0.1 0.05"'), 1.0, 2.0, qvel=[1.0, 1.0, 0, 0, 0, 0])
    along, across, _ = (4 + 1000 * v for v in water_taken_along(BuoyancySpec(shape=Shape(kind=BOX, size=(0.4, 0.2, 0.1)))))
    np.testing.assert_allclose(data.qvel[:3], [1 / (1 + 10.5 * 2.0 / along), 1 / (1 + 21 * 2.0 / across), 0.0], atol=1e-9)


def test_a_cube_going_edge_on_is_held_less_than_face_on():
    # Measured: 1.05 face on, 0.80 edge on (on a face's area). Here 1.05 / sqrt 2 = 0.74.
    # (A body heavy enough not to be slowed, so the water it takes along holds nothing back.)
    model = body(dt=1e-6, mass=4e6, inertia="3e4 3e4 3e4")
    model.opt.gravity[:] = 0.0
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=1.0)], water=LEVEL)
    data = mujoco.MjData(model)
    data.qpos[2], data.qvel[:2] = -5.0, [1.0, 1.0]
    mujoco.mj_forward(model, data)
    fluids.apply(data)
    cd = np.linalg.norm(data.xfrc_applied[1][:2]) / (0.5 * 1000 * 0.04 * 2.0)
    assert abs(cd - 1.05 / math.sqrt(2)) < 1e-4 and abs(cd - 0.80) < 0.08


def test_a_tilted_bottom_lifts():
    # A slab 0.4 x 0.4 x 0.05, neither floating nor sinking, its nose 10 degrees up, at 2 m/s
    # along x: its bottom meets 2 sin 10 of that, 1/2 1000 1.05 0.16 (2 sin 10)2 = 10.1 N along
    # its normal, which lifts it and holds it back; its ends meet 2 cos 10.
    model = body('type="box" size="0.2 0.2 0.025"', dt=1e-6, mass=4e6, inertia="3e4 3e4 3e4")
    model.opt.gravity[:] = 0.0
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=1.0)], water=LEVEL)
    data = mujoco.MjData(model)
    tilt = math.radians(10.0)
    data.qpos[2], data.qvel[0] = -5.0, 2.0
    data.qpos[3:7] = [math.cos(tilt / 2), 0.0, -math.sin(tilt / 2), 0.0]  # about y, nose (x) up
    mujoco.mj_forward(model, data)
    fluids.apply(data)
    bottom = 0.5 * 1000 * 1.05 * 0.16 * (2.0 * math.sin(tilt)) ** 2
    ends = 0.5 * 1000 * 1.05 * 0.02 * (2.0 * math.cos(tilt)) ** 2
    lifted = data.xfrc_applied[1][:3]
    np.testing.assert_allclose(lifted, [-bottom * math.sin(tilt) - ends * math.cos(tilt), 0.0,
                                                           bottom * math.cos(tilt) - ends * math.sin(tilt)], atol=1e-3)
    assert lifted[2] > 2.5


def test_a_spinning_cube_is_stopped_by_the_drag_of_its_faces():
    # About z at 5 rad/s. A slice of the cube at y goes along x at w y and is held with
    # 1/2 rho cd s dy (w y)2, at the arm y: summed over the cube 1/2 rho cd s w2 s4 / 32, and
    # as much from the slices at x that go along y. So w = w0 / (1 + c w0 t / I).
    s, w0, inertia = 0.2, 5.0, 0.03
    c = 2 * 0.5 * 1000 * 1.05 * s * s ** 4 / 32
    data = run(body(), 1.0, 2.0, qvel=[0, 0, 0, 0, 0, w0])
    assert abs(data.qvel[5] - w0 / (1 + c * w0 * 2.0 / inertia)) < 1e-6
    assert np.abs(data.qvel[:5]).max() < 1e-9


def test_a_light_body_thrown_into_the_water_comes_to_rest():
    # 50 g on the same cube: an eighth of the water's weight, at 11 m/s and tumbling. The
    # drag of the moment would throw it back harder than it came, step after step.
    data = run(body(mass=0.05, inertia="0.0004 0.0004 0.0004"), 0.05 / 8.0, 6.0, z=-1.0, qvel=[8.0, 0, -8.0, 3.0, 4.0, 5.0])
    assert np.abs(data.qvel[:3]).max() < 0.5 and abs(data.qpos[2] - 0.1 + 0.2 / 160) < 0.05


def test_what_is_out_of_the_water_is_not_held():
    # Half under (its middle at the level), 0.5 m/s along x: half of the face, 2.625 N, at
    # the half that is under - s / (2 cbrt 4) below the middle, which heels it.
    model = body(dt=1e-5, mass=4e6, inertia="3e4 3e4 3e4")
    model.opt.gravity[:] = 0.0
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.5)], water=LEVEL)
    data = mujoco.MjData(model)
    data.qvel[0] = 0.5
    mujoco.mj_forward(model, data)
    fluids.apply(data)
    # The half above meets the air as much above the middle, 1.225 / 1000 of that.
    drag, air = 0.5 * 21 * 0.25, 0.5 * 21 * 0.25 * 1.225e-3
    np.testing.assert_allclose(data.xfrc_applied[1][[0, 1, 4]], [-drag - air, 0.0, (drag - air) * 0.2 / (2 * 4 ** (1 / 3))], atol=1e-4)
    # Above the water: nothing.
    model = body()
    model.opt.gravity[:] = 0.0
    data = run(model, 0.5, 1.0, z=3.0, qvel=[0.5, 0, 0, 0, 0, 1.0])
    assert abs(data.qvel[0] - 0.5) < 1e-12 and abs(data.qvel[5] - 1.0) < 1e-12


def test_the_water_a_shape_takes_along():
    spec = lambda kind, size: BuoyancySpec(shape=Shape(kind=kind, size=size))
    ball = 4 / 3 * math.pi * 1e-3
    np.testing.assert_allclose(water_taken_along(spec(SPHERE, (0.1, 0.0, 0.0))), [ball / 2] * 3, rtol=1e-6)  # half its volume
    long = water_taken_along(spec(CYLINDER, (0.05, 5.0, 0.0)))  # a long cylinder: its volume across, next to nothing along
    assert abs(long[0] / (math.pi * 0.0025 * 5) - 1) < 4e-3 and long[2] < 0.002 * long[0]
    # A thin square of side 1, as the disc in it (8/3 r3) by its greater area: 0.64 m3 square to it.
    flat = water_taken_along(spec(BOX, (1.0, 1.0, 0.001)))
    assert abs(flat[2] - 8 / 3 * 0.125 * 6 / math.pi) < 1e-3 and flat[0] < 1e-5


def test_a_body_pushed_speeds_up_with_the_water_it_takes_along():
    # 4 kg and 4 kg of water, 8 N, no drag: 1 m/s2.
    model = body()
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=1.0, drag_coefficient=0.0)], water=LEVEL)
    data = mujoco.MjData(model)
    data.qpos[2] = -5.0
    mujoco.mj_forward(model, data)
    for _ in range(500):
        fluids.apply(data)
        data.qfrc_applied[0] = 8.0
        mujoco.mj_step(model, data)
    assert abs(data.qvel[0] - 1.0) < 2e-3 and abs(data.qvel[2]) < 1e-9


@pytest.mark.parametrize("mass", [4.0, 0.5, 0.05])
def test_what_hits_the_water_shares_its_motion_with_the_water_it_takes_along(mass):
    # A cube at 3 m/s, without weight and without drag: all under it has m / (m + 4 kg) of
    # its speed (von Karman). The force of it is m_a' v2 = 4 kg / 0.2 m x 9 at the touch.
    model = body(mass=mass, inertia="0.01 0.01 0.01")
    model.opt.gravity[:] = 0.0
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=1.0, drag_coefficient=0.0)], water=LEVEL)
    data = mujoco.MjData(model)
    data.qpos[2], data.qvel[2] = 0.11, -3.0
    mujoco.mj_forward(model, data)
    hardest = 0.0
    while data.qpos[2] > -0.3:
        fluids.apply(data)
        hardest = max(hardest, data.xfrc_applied[1][2])
        mujoco.mj_step(model, data)
    assert abs(data.qvel[2] + 3.0 * mass / (mass + 4.0)) < 1e-6
    if mass == 4.0:
        assert abs(hardest - 180.0) < 12.0


def test_the_water_does_not_push_out_what_leaves_it():
    # The same cube going up out of the water: it keeps its speed (and is not given the
    # water's as well, which would double it).
    model = body()
    model.opt.gravity[:] = 0.0
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=1.0, drag_coefficient=0.0)], water=LEVEL)
    data = mujoco.MjData(model)
    data.qpos[2], data.qvel[2] = -0.2, 3.0
    mujoco.mj_forward(model, data)
    while data.qpos[2] < 0.3:
        fluids.apply(data)
        mujoco.mj_step(model, data)
    assert abs(data.qvel[2] - 3.0) < 1e-9


def test_the_skin_a_shape_has():
    spec = lambda kind, size, **more: BuoyancySpec(shape=Shape(kind=kind, size=size, **more))
    np.testing.assert_allclose(skin_areas(spec(BOX, (0.4, 0.2, 0.1))), [0.04, 0.08, 0.16])
    np.testing.assert_allclose(skin_areas(spec(CYLINDER, (0.1, 0.5, 0.0))), [math.pi * 0.05, math.pi * 0.05, 2 * math.pi * 0.01])
    corners = [(x, y, z) for x in (0.0, 0.4) for y in (0.0, 0.2) for z in (0.0, 0.1)]
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    np.testing.assert_allclose(skin_areas(spec(MESH, (1.0, 1.0, 1.0), vertices=corners, triangles=faces)), [0.04, 0.08, 0.16])


def rubbed(kind, size, velocity, turning=(0.0, 0.0, 0.0), z=-5.0):
    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=kind, size=size), hydrodynamic=True)])
    where = np.array([[[0.0, 0.0, z]]])
    force, torque = bodies.friction(where, np.eye(3)[None, None], where, np.array([[velocity]], dtype=float), np.array([[turning]], dtype=float), 0.0)
    return force[0, 0], torque[0, 0]


def test_the_friction_is_on_the_skin_along_the_motion():
    ittc = lambda reynolds: 0.075 / (math.log10(reynolds) - 2) ** 2
    # A hull 4 x 1 x 0.5 at 2 m/s along its length: Re 8e6, on its sides and its bottom and
    # top (2 x 4 x 0.5 + 2 x 4 x 1 = 12 m2), not on its ends.
    force, _ = rubbed(BOX, (4.0, 1.0, 0.5), (2.0, 0.0, 0.0))
    np.testing.assert_allclose(force, [-0.5 * 1000 * ittc(8e6) * 12.0 * 4.0, 0.0, 0.0], atol=1e-9)
    # Across: Re 2e6, on its ends and its bottom and top (2 x 1 x 0.5 + 2 x 4 x 1 = 9 m2).
    force, _ = rubbed(BOX, (4.0, 1.0, 0.5), (0.0, 2.0, 0.0))
    np.testing.assert_allclose(force, [0.0, -0.5 * 1000 * ittc(2e6) * 9.0 * 4.0, 0.0], atol=1e-9)
    # Half under (its middle at the water): half of it.
    force, _ = rubbed(BOX, (4.0, 1.0, 0.5), (2.0, 0.0, 0.0), z=0.0)
    np.testing.assert_allclose(force, [-0.5 * 1000 * ittc(8e6) * 6.0 * 4.0, 0.0, 0.0], atol=1e-9)
    # A long cylinder along its axis: its side, 2 pi r l.
    force, _ = rubbed(CYLINDER, (0.1, 5.0, 0.0), (0.0, 0.0, 2.0), z=-9.0)
    np.testing.assert_allclose(force, [0.0, 0.0, -0.5 * 1000 * ittc(1e7) * 2 * math.pi * 0.1 * 5.0 * 4.0], atol=1e-9)
    # A sphere: 3 pi / 16 of its skin, what the friction all over it sums to.
    force, _ = rubbed(SPHERE, (0.5, 0.0, 0.0), (2.0, 0.0, 0.0))
    np.testing.assert_allclose(force, [-0.5 * 1000 * ittc(2e6) * 4 * math.pi * 0.25 * 3 * math.pi / 16 * 4.0, 0.0, 0.0], atol=1e-9)


def test_a_slow_small_body_has_a_laminar_skin():
    # 0.2 m at 0.1 m/s: Re 2e4, Blasius's 1.328 / sqrt Re, on 4 x 0.04 m2.
    force, _ = rubbed(BOX, (0.2, 0.2, 0.2), (0.1, 0.0, 0.0))
    np.testing.assert_allclose(force, [-0.5 * 1000 * 1.328 / math.sqrt(2e4) * 0.16 * 0.01, 0.0, 0.0], atol=1e-12)
    # At rest: none, and nothing that is not a number.
    force, torque = rubbed(BOX, (0.2, 0.2, 0.2), (0.0, 0.0, 0.0))
    assert (force == 0.0).all() and (torque == 0.0).all()


def test_a_body_that_only_turns_is_rubbed_too():
    force, torque = rubbed(BOX, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), turning=(0.0, 0.0, 2.0))
    assert np.abs(force).max() < 1e-9 and abs(torque[0]) < 1e-9 and abs(torque[1]) < 1e-9
    assert -5.0 < torque[2] < -0.5


def test_the_wind_pushes_what_is_above_the_water():
    # Half out of the water in a wind: the air on the upper half and the water on the lower
    # one, on the same area with the same cd, meet at u = wind / (1 + sqrt(1000 / 1.225)).
    # (A slab: a cube of half the water's density does not float upright. And a wind of
    # 3 m/s: at 0.1 m/s it makes next to no waves, at 0.3 m/s they would hold it back.)
    model = body(mass=4e6, inertia="3e4 3e4 3e4")  # (heavy enough to stay at rest)
    model.opt.gravity[:] = 0.0
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.5)], water=LEVEL, wind=(10.0, 0.0, 0.0))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fluids.apply(data)
    np.testing.assert_allclose(data.xfrc_applied[1][0], 0.5 * 1.225 * 1.05 * 0.02 * 100.0, rtol=1e-4)  # at rest: 1.29 N
    model = body('type="box" size="0.3 0.3 0.05"', mass=18.0, inertia="0.555 0.555 1.08")
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.5)], water=LEVEL, wind=(3.0, 0.0, 0.0))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(30000):
        fluids.apply(data)
        mujoco.mj_step(model, data)
    assert abs(data.qvel[0] / (3.0 / (1 + math.sqrt(1000 / 1.225))) - 1) < 3e-3


def j0(x):
    return sum((-1) ** m * (x / 2) ** (2 * m) / math.factorial(m) ** 2 for m in range(40))


def test_bessel_j0():
    from mjaerohydro.backend import NumpyBackend
    from mjaerohydro.buoyancy import bessel_j0

    x = np.linspace(0.0, 12.0, 241)
    np.testing.assert_allclose(bessel_j0(NumpyBackend(), x), [j0(v) for v in x], atol=1e-7)


def waves_of(mass, inertia):
    """What the waves hold of a slab 2 x 2 x 1 of 0.6 of the water's density, floating 0.6 deep."""
    from mjaerohydro import FROM_GEOMETRY

    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=BOX, size=(2.0, 2.0, 1.0)), mode=FROM_GEOMETRY)])
    where, upright = np.array([[[0.0, 0.0, -0.1]]]), np.eye(3)[None, None]
    points, under, _, _ = bodies._voxels(where, upright, 0.0, 0.0)
    return bodies.wave_making(np.array([mass]), np.diag([inertia] * 3)[None, None], np.zeros((1, 1, 6, 6)), points, under, upright, where,
                              1000.0, 9.81)[0, 0]


def test_the_waves_a_heaving_and_a_rolling_body_makes():
    # Its waterplane: four patches of 1 m2, d = 2 / sqrt 3 m apart (where they have the
    # waterplane's second moment, 2 x 2^3 / 12). 2400 kg on 1000 x 9.81 x 4 N/m heave
    # at w = 4.04 rad/s, waves of k = w2 / g = 1.67 /m:
    # b = 1/2 rho w k e^(-2 k T) x 4 (1 + 2 J0(k d) + J0(k d sqrt 2)).
    K = waves_of(2400.0, 800.0)
    w = math.sqrt(1000 * 9.81 * 4 / 2400)
    k = w * w / 9.81
    d = 2 / math.sqrt(3)
    np.testing.assert_allclose(K[2, 2], 0.5 * 1000 * w * k * math.exp(-1.2 * k) * 4 * (1 + 2 * j0(k * d) + j0(k * d * math.sqrt(2))), rtol=1e-6)
    # Rolling: held upright by the waterplane (4/3 m4) less what the weight above the
    # buoyancy takes (2.4 m3 x 1/6 m), 800 kg m2: w = 3.38 rad/s. The patches go up and down
    # against each other, d / 2 from the axis: b = 1/2 rho w k e^(-2 k T) d2 (1 - J0(k d sqrt 2)).
    w = math.sqrt(1000 * 9.81 * (4 / 3 - 0.4) / 800)
    k = w * w / 9.81
    rolling = 0.5 * 1000 * w * k * math.exp(-1.2 * k) * d * d * (1 - j0(k * d * math.sqrt(2)))
    np.testing.assert_allclose([K[3, 3], K[4, 4]], [rolling, rolling], rtol=1e-6)
    assert np.abs(K - np.diag(np.diag(K))).max() < 1e-9 and K[0, 0] == K[1, 1] == K[5, 5] == 0.0
    assert np.linalg.eigvalsh(K).min() > -1e-9  # it only takes


def test_a_small_body_in_long_waves():
    # So heavy that it swings slowly, the waves far longer than it is: rho w3 A2 / (2 g)
    # heaving, rho w k3 I2 / 4 rolling (I the waterplane's second moment, 4/3 m4).
    K = waves_of(2.4e6, 8e5)
    w = math.sqrt(1000 * 9.81 * 4 / 2.4e6)
    assert abs(K[2, 2] / (1000 * w ** 3 * 16 / (2 * 9.81)) - 1) < 3e-3
    w = math.sqrt(1000 * 9.81 * (4 / 3 - 0.4) / 8e5)
    assert abs(K[3, 3] / (1000 * w * (w * w / 9.81) ** 3 * (4 / 3) ** 2 / 4) - 1) < 3e-3


def test_what_is_all_under_or_would_fall_over_makes_no_waves():
    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=BOX, size=(2.0, 2.0, 1.0)), density=0.6)])
    upright = np.eye(3)[None, None]
    for z, inertia, quiet in ((-3.0, 800.0, [2, 3, 4]), (-0.1, 800.0, []), (0.4, 800.0, [3, 4])):  # deep; afloat; riding high, top-heavy
        where = np.array([[[0.0, 0.0, z]]])
        points, under, _, _ = bodies._voxels(where, upright, 0.0, 0.0)
        K = bodies.wave_making(np.array([2400.0]), np.diag([inertia] * 3)[None, None], np.zeros((1, 1, 6, 6)), points, under, upright,
                               where + [0.0, 0.0, 6.0 if z > 0 else 0.0], 1000.0, 9.81)[0, 0]
        assert np.isfinite(K).all() and all(K[i, i] == 0.0 for i in quiet) and all(K[i, i] > 0.0 for i in {2, 3, 4} - set(quiet))


def test_a_bobbing_and_a_rocking_slab_come_to_rest():
    # 0.6 x 0.6 x 0.1 of half the water's density, let go 3 cm too high and 5 degrees aslant.
    model = body('type="box" size="0.3 0.3 0.05"', mass=18.0, inertia="0.555 0.555 1.08")
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.5)], water=LEVEL)
    data = mujoco.MjData(model)
    data.qpos[2] = 0.03
    data.qpos[3:7] = [math.cos(math.radians(2.5)), math.sin(math.radians(2.5)), 0.0, 0.0]
    mujoco.mj_forward(model, data)
    swing = []
    for i in range(5000):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        swing.append((abs(data.qpos[2]), abs(data.qpos[4])))
    swing = np.array(swing)
    assert swing[:500].max(axis=0)[0] > 0.02 and swing[:500].max(axis=0)[1] > 0.02  # it did swing
    assert swing[4000:].max(axis=0)[0] < 2e-4 and swing[4000:].max(axis=0)[1] < 2e-3


def wake_of(kind, size, z, speed, course=(1.0, 0.0, 0.0), turned=None, limit=False):
    from mjaerohydro import FROM_GEOMETRY

    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=kind, size=size), mode=FROM_GEOMETRY)])
    where = np.array([[[0.0, 0.0, z]]])
    attitude = (np.eye(3) if turned is None else turned)[None, None]
    force, torque = bodies.wave_resistance(where, attitude, where, np.array([[course]], dtype=float) * speed, 0.0, limit=limit)
    return force[0, 0], torque[0, 0], bodies


def michell(length, beam, draught, speed, n=200000):
    """Michell's integral of a hull that is a box (with its beam's own interference)."""
    k0 = 9.81 / speed ** 2
    u = (np.arange(n) + 0.5) * 8.0 / n
    lam = np.cosh(u)
    kx, ky, k = k0 * lam, k0 * lam * np.sinh(u), k0 * lam * lam
    size = length * beam * (1 - np.exp(-k * draught)) * np.sinc(kx * length / 2 / np.pi) * np.sinc(ky * beam / 2 / np.pi)
    return 1000 * k0 ** 2 * speed ** 2 / np.pi * np.sum(size * size) * 8.0 / n


@pytest.mark.parametrize("speed", [1.0, 2.0, 2.5, 4.0, 6.0])
def test_the_wave_resistance_of_a_hull_is_michells(speed):
    # 4 x 1 m, 0.5 m deep (a box of 1 m, half under), with the water it takes along its course.
    # (The linear theory by itself: its ends are blunt, see the limit below.)
    force, torque, bodies = wake_of(BOX, (4.0, 1.0, 1.0), 0.0, speed)
    pushed = 1 + float(bodies.taken_along[0, 0]) / 4.0
    np.testing.assert_allclose(force, [-michell(4.0, 1.0, 0.5, speed) * pushed ** 2, 0.0, 0.0], rtol=2e-4, atol=1e-9)
    np.testing.assert_allclose(torque, [0.0, -0.25 * force[0], 0.0], atol=1e-9)  # at the middle of what is under


def test_the_wave_resistance_has_humps_and_hollows():
    # The bow's waves and the stern's meet: at a Froude number of 0.32 they add, at 0.40 less.
    hump, hollow = (-wake_of(BOX, (4.0, 1.0, 1.0), 0.0, speed)[0][0] for speed in (2.0, 2.5))
    assert hump > 1.5 * hollow > 0.0


def test_the_wave_resistance_of_a_sphere_far_under_is_havelocks():
    # A sphere of 0.5 m, 1.5 m under: a doublet of U a3 / 2,
    # R = 16 pi rho k0^4 M^2 x the integral of sec^5 theta e^(-2 k0 f sec^2 theta).
    theta = (np.arange(200000) + 0.5) * (math.pi / 2) / 200000
    for speed, close in ((3.0, 0.02), (5.0, 0.01)):
        k0 = 9.81 / speed ** 2
        doublet = speed * 0.125 / 2
        havelock = 16 * math.pi * 1000 * k0 ** 4 * doublet ** 2 * np.sum(np.cos(theta) ** -5 * np.exp(-2 * k0 * 1.5 / np.cos(theta) ** 2)) * (math.pi / 2) / 200000
        force, _, _ = wake_of(SPHERE, (0.5, 0.0, 0.0), -1.5, speed)
        assert abs(-force[0] / havelock - 1) < close
    # Ten times as deep: none to speak of.
    assert abs(wake_of(SPHERE, (0.5, 0.0, 0.0), -15.0, 3.0)[0][0]) < 1e-6


def test_the_wave_resistance_is_against_the_course_whatever_it_is():
    along = wake_of(BOX, (4.0, 1.0, 1.0), 0.0, 2.0)[0]
    # The same hull turned a quarter, going along the world's y.
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(wake_of(BOX, (4.0, 1.0, 1.0), 0.0, 2.0, course=(0.0, 1.0, 0.0), turned=quarter)[0], [0.0, along[0], 0.0], atol=1e-9)
    # Broadside it makes far more of a wake.
    broadside = wake_of(BOX, (4.0, 1.0, 1.0), 0.0, 2.0, course=(0.0, 1.0, 0.0))[0]
    assert broadside[1] < 2.0 * along[0] and abs(broadside[0]) < 1e-9
    # At rest, out of the water: none, and nothing that is not a number.
    for z, speed in ((0.0, 0.0), (5.0, 2.0)):
        force, torque, _ = wake_of(BOX, (4.0, 1.0, 1.0), z, speed)
        assert (force == 0.0).all() and (torque == 0.0).all()


def test_the_wave_resistance_is_no_more_than_the_waters_surface_can_carry():
    # The same hull, 1 m wide: its blunt ends ask for waves four times as high as water
    # meeting them at U can rise, U2 / 2g. A wave of that height at the bow and one at the
    # stern take rho U4 W / (8 g).
    for speed, linear in ((1.0, 266.0), (2.0, 1351.0), (2.5, 828.0)):
        bound = 1000 * speed ** 4 * 1.0 / (8 * 9.81)
        assert bound < linear
        np.testing.assert_allclose(wake_of(BOX, (4.0, 1.0, 1.0), 0.0, speed, limit=True)[0], [-bound, 0.0, 0.0], rtol=1e-9)
    # Fast, its waves are lower than that: Michell's value as it is.
    for speed in (4.0, 6.0):
        np.testing.assert_allclose(wake_of(BOX, (4.0, 1.0, 1.0), 0.0, speed, limit=True)[0], wake_of(BOX, (4.0, 1.0, 1.0), 0.0, speed)[0], rtol=1e-12)
    # A hull a tenth as wide makes waves a tenth as high, a hundredth of the resistance - and
    # keeps Michell's value from a Froude number of 0.3 on.
    for speed in (2.0, 2.5, 4.0):
        thin = wake_of(BOX, (4.0, 0.1, 1.0), 0.0, speed, limit=True)[0]
        np.testing.assert_allclose(thin, wake_of(BOX, (4.0, 0.1, 1.0), 0.0, speed)[0], rtol=1e-12)
        assert -thin[0] < 1000 * speed ** 4 * 0.1 / (8 * 9.81)
    # The sphere far under, and a hull going broadside (4 m wide across its course).
    np.testing.assert_allclose(wake_of(SPHERE, (0.5, 0.0, 0.0), -1.5, 3.0, limit=True)[0], wake_of(SPHERE, (0.5, 0.0, 0.0), -1.5, 3.0)[0], rtol=1e-12)
    broadside = wake_of(BOX, (4.0, 1.0, 1.0), 0.0, 1.0, course=(0.0, 1.0, 0.0), limit=True)[0]
    np.testing.assert_allclose(broadside, [0.0, -1000 * 4.0 / (8 * 9.81), 0.0], rtol=1e-9)
