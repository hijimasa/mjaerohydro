"""Trains of waves on deep water (Wave, sea()) and what they do to bodies: the water's own
motion and pressure against the theory of small waves, and bodies in them against the
paths of the water's particles."""
import math

import numpy as np
import pytest

from mjaerohydro import WATER, Extent, Float, Propeller, Settings, Water, Wave, Waves, sea
from mjaerohydro.buoyancy import BOX, BuoyancySpec, FloatingBodies, Shape

A, T = 0.2, 4.0  # a wave of 0.4 m from trough to crest, every 4 s
W = 2 * math.pi / T
K = W * W / 9.81
SWELL = Water(0.0, Wave(height=2 * A, period=T), Extent(bounded=False))
SEA = Water(0.0, sea(0.6, 5.0, spread=40.0, components=12, seed=2), Extent(bounded=False))


def places(n=100, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-30.0, 30.0, (n, 3))
    p[:, 2] = rng.uniform(-6.0, -0.5, n)
    return p


def test_a_wave_is_as_long_and_as_fast_as_deep_water_makes_it():
    length = 9.81 * T * T / (2 * math.pi)
    x = np.linspace(0.0, 2 * length, 2001)
    points = np.stack([x, 0 * x, 0 * x], -1)
    level, normal = SWELL.at(points, 0.0)
    np.testing.assert_allclose(level, A * np.cos(2 * math.pi * x / length), atol=1e-12)
    np.testing.assert_allclose(SWELL.at(points + [length / 4, 0, 0], T / 4)[0], level, atol=1e-12)  # a quarter on in a quarter of the period
    slope = np.gradient(level, x)
    np.testing.assert_allclose(-normal[1:-1, 0] / normal[1:-1, 2], slope[1:-1], atol=1e-4)
    assert SWELL.top() == pytest.approx(A) and SWELL.moves


def test_a_wave_running_aslant():
    water = Water(1.0, Wave(height=0.4, period=4.0, direction=90.0, phase=90.0))
    level, _ = water.at(np.array([[5.0, 0.0, 0.0], [0.0, 9.81 * 16 / (2 * math.pi) / 4, 0.0]]), 0.0)
    np.testing.assert_allclose(level, [1.0, 1.0 - 0.2], atol=1e-12)  # along y; a quarter behind at the origin


@pytest.mark.parametrize("water", [SWELL, SEA])
def test_the_pressure_falls_as_the_water_is_quickened(water):
    # Euler: -grad p / rho = Du/Dt + g up, with p = rho g head.
    p, t, h = places(), 3.7, 1e-5
    fall = np.stack([(water.head(p + h * np.eye(3)[k], t) - water.head(p - h * np.eye(3)[k], t)) / (2 * h) for k in range(3)], -1)
    velocity, quickening = water.motion(p, t)
    np.testing.assert_allclose(-9.81 * fall - [0.0, 0.0, 9.81], quickening, atol=1e-7)
    # ... which is the change at a place and the change in going on with the water:
    at_a_place = (water.motion(p, t + h)[0] - water.motion(p, t - h)[0]) / (2 * h)
    along = np.stack([(water.motion(p + h * np.eye(3)[k], t)[0] - water.motion(p - h * np.eye(3)[k], t)[0]) / (2 * h) for k in range(3)], -1)
    np.testing.assert_allclose(at_a_place + np.einsum("nij,nj->ni", along, velocity), quickening, atol=1e-7)
    np.testing.assert_allclose(np.trace(along, axis1=1, axis2=2), 0.0, atol=1e-8)  # and no water is made or lost


def test_the_waters_particles_go_round_in_circles_that_shrink_with_the_depth():
    for depth in (0.5, 2.0, 8.0):
        speeds = np.array([SWELL.motion(np.array([[0.0, 0.0, -depth]]), t)[0][0] for t in np.linspace(0.0, T, 81)])
        np.testing.assert_allclose(np.hypot(speeds[:, 0], speeds[:, 2]), A * W * math.exp(-K * depth), rtol=1e-12)
        assert speeds[0, 0] > 0.0 and abs(speeds[0, 2]) < 1e-12  # forwards in the crest
        np.testing.assert_allclose(speeds[20], [0.0, 0.0, -A * W * math.exp(-K * depth)], atol=1e-12)  # a quarter on, behind the crest: the water goes down


def test_far_down_the_waves_are_not_felt_and_at_the_surface_the_pressure_is_none():
    x = np.linspace(0.0, 50.0, 101)
    deep = np.stack([x, 0 * x, 0 * x - 80.0], -1)
    # (Far down the pressure is that of the depth and of the speed the water has at the surface, a w.)
    np.testing.assert_allclose(SWELL.head(deep, 1.3), 80.0 + (A * W) ** 2 / (2 * 9.81), atol=1e-6)
    np.testing.assert_allclose(SWELL.motion(deep, 1.3)[0], 0.0, atol=1e-8)
    level, _ = SWELL.at(deep, 1.3)
    surface = np.stack([x, 0 * x, level], -1)
    assert np.abs(SWELL.head(surface, 1.3)).max() < 1.1 * A * A * K  # but for the square of the steepness
    assert np.all(SWELL.head(surface + [0, 0, 0.5], 1.3) < 0.0) and np.all(SWELL.head(surface - [0, 0, 0.5], 1.3) > 0.0)


def test_a_sea_has_the_height_asked_for():
    trains = sea(1.0, 6.0, direction=20.0, spread=30.0, components=40, seed=1)
    assert sum(0.5 * (0.5 * t.height) ** 2 for t in trains) == pytest.approx(1.0 / 16.0)  # four times the root mean square
    assert all(-10.0 - 1e-9 <= t.direction <= 50.0 + 1e-9 for t in trains)
    periods = sorted(t.period for t in trains)
    assert periods[0] < 6.0 < periods[-1] and 4.0 < float(np.median(periods)) < 6.0
    water = Water(0.0, trains)
    t = np.arange(0.0, 4000.0, 0.37)
    assert 4 * water.at(np.zeros((len(t), 3)), t)[0].std() == pytest.approx(1.0, rel=0.03)
    again = sea(1.0, 6.0, direction=20.0, spread=30.0, components=40, seed=1)
    assert [(t.direction, t.phase) for t in again] == [(t.direction, t.phase) for t in trains]
    assert all(t.direction == 0.0 for t in sea(1.0, 6.0, spread=0.0))


def test_the_mesh_of_waves_and_level_water_have_no_motion_of_their_own():
    for water in (Water(0.5, Waves(enabled=False)), Water(0.5, Waves())):
        p = places(10)
        assert not water.moves
        np.testing.assert_allclose(water.head(p, 2.0), water.at(p, 2.0)[0] - p[:, 2])
        assert np.all(water.motion(p, 2.0)[0] == 0.0) and np.all(water.motion(p, 2.0)[1] == 0.0)


def small_box(position, time, wave_motion=True, size=0.1):
    bodies = FloatingBodies([BuoyancySpec(shape=Shape(kind=BOX, size=(size,) * 3), density=1.0)])
    force, torque, _ = bodies.buoyancy(np.array([1000.0 * size ** 3]), np.array(position, dtype=float).reshape(1, 1, 3), np.eye(3)[None, None], SWELL,
                                       np.full((1, 1, 1), time), wave_motion=wave_motion)
    return force[0, 0], torque[0, 0]


@pytest.mark.parametrize("depth", [1.0, 4.0])
def test_the_waves_push_a_small_body_under_them_as_they_quicken_the_water_in_its_place(depth):
    # Froude and Krylov: the water it displaces, 1 kg, would be quickened so - by less the deeper.
    for time in (0.0, 0.5, 1.0, 1.7):
        force, _ = small_box((0.3, 0.0, -depth), time)
        _, quickening = SWELL.motion(np.array([[0.3, 0.0, -depth]]), time)
        np.testing.assert_allclose(force, quickening[0] + [0.0, 0.0, 9.81], atol=2e-4)
    forces = np.array([small_box((0.3, 0.0, -depth), t)[0] for t in np.linspace(0.0, T, 41)])
    assert np.ptp(forces[:, 0]) / 2 == pytest.approx(A * W * W * math.exp(-K * depth), rel=5e-3)
    # Without the water's motion the surface's slope is felt at any depth, and nothing up and down.
    forces = np.array([small_box((0.3, 0.0, -depth), t, wave_motion=False)[0] for t in np.linspace(0.0, T, 41)])
    assert np.ptp(forces[:, 0]) / 2 == pytest.approx(9.81 * A * K, rel=5e-3)
    np.testing.assert_allclose(forces[:, 2], 9.81, atol=1e-9)


# ---- bodies in waves, in MuJoCo -----------------------------------------------------------

def swim(geom, afloat, seconds, depth=0.0, **settings):
    """A body left in the wave with the water's own motion: (time, x, z) step by step."""
    mujoco = pytest.importorskip("mujoco")
    from mjaerohydro.mujoco import MujocoFluids

    model = mujoco.MjModel.from_xml_string(f'<mujoco><option timestep="0.002"/><worldbody><body name="b"><freejoint/>{geom}</body></worldbody></mujoco>')
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.5 if afloat else 1.0)], water=SWELL, settings=Settings(**settings))
    data = mujoco.MjData(model)
    data.qpos[2] = A if afloat else -depth + A * math.exp(-K * depth)  # in the crest, at the top of its round
    data.qvel[:3] = SWELL.motion(np.array([[0.0, 0.0, -depth]]), 0.0)[0][0]
    mujoco.mj_forward(model, data)
    path = []
    for _ in range(int(round(seconds / 0.002))):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        path.append((data.time, data.qpos[0], data.qpos[2]))
    return np.array(path)


def rounds(path, last):
    """Over the last period: how far it swings along and up, and how fast it is carried on."""
    one = path[(path[:, 0] > last - T + 1e-9) & (path[:, 0] <= last + 1e-9)]
    carried = (one[-1, 1] - one[0, 1]) / (one[-1, 0] - one[0, 0])
    return np.ptp(one[:, 1] - carried * (one[:, 0] - one[0, 0])) / 2, np.ptp(one[:, 2]) / 2, carried


def test_a_body_as_dense_as_water_goes_round_with_the_water_about_it():
    path = swim('<geom name="hull" type="box" size="0.05 0.05 0.05" density="1000" contype="0" conaffinity="0"/>', False, 8.0, depth=1.0)
    along, up, carried = rounds(path, 8.0)
    circle = A * math.exp(-K * 1.0)
    assert along == pytest.approx(circle, rel=0.01) and up == pytest.approx(circle, rel=0.01)
    assert abs(carried) < 0.01 and abs(path[-1, 2] - path[0, 2]) < 0.01  # and stays where it is, but for the water's own slow drift


def test_a_slab_afloat_rides_the_wave_and_is_carried_on_no_faster_than_the_water():
    slab = '<geom name="hull" type="box" size="0.3 0.3 0.05" density="500" contype="0" conaffinity="0"/>'
    path = swim(slab, True, 12.0)
    along, up, carried = rounds(path, 12.0)
    assert along == pytest.approx(A, rel=0.02) and up == pytest.approx(A, rel=0.02)
    drift = A * A * W * K  # Stokes: what the water at the surface is carried on by
    assert -0.5 * drift < carried < 2.0 * drift
    # With the waves as a surface only, it slides down their fronts and is carried off.
    path = swim(slab, True, 12.0, wave_motion=False)
    assert rounds(path, 12.0)[2] > 5.0 * drift


def test_a_propeller_and_a_wing_meet_the_water_as_it_moves_in_the_wave():
    mujoco = pytest.importorskip("mujoco")
    from mjaerohydro import Surface
    from mjaerohydro.mujoco import MujocoFluids
    from mjaerohydro.propeller import Propellers

    model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody><body name="b" pos="0 0 -1"><freejoint/>
<inertial pos="0 0 0" mass="2000" diaginertia="900 900 900"/><site name="screw" euler="0 90 0"/><site name="fin" pos="0 0 -0.5"/></body></worldbody></mujoco>''')
    spec = Propeller(site="screw", diameter=0.2, pitch=0.2, blades=3, chord=0.05, fluid_medium=WATER)
    forces = {}
    for on in (True, False):
        fluids = MujocoFluids(model, propellers=[spec], water=SWELL, settings=Settings(wave_motion=on), current=(0.1, 0.0, 0.0))
        data = mujoco.MjData(model)
        data.time = 0.8
        mujoco.mj_forward(model, data)
        fluids.apply(data)
        forces[on] = data.xfrc_applied[1, :3].copy()
    # Not turning, the screw is dragged by the water that comes at it: the current, and the wave's.
    alone = Propellers([spec])
    stream = SWELL.motion(np.array([[0.0, 0.0, -1.0]]), 0.8)[0][0] + [0.1, 0.0, 0.0]
    np.testing.assert_allclose(forces[True], alone.forces(np.array([[[1.0, 0.0, 0.0]]]), np.zeros((1, 1, 3)), current=stream, under=1.0)[0][0, 0], atol=1e-9)
    np.testing.assert_allclose(forces[False], alone.forces(np.array([[[1.0, 0.0, 0.0]]]), np.zeros((1, 1, 3)), current=(0.1, 0.0, 0.0), under=1.0)[0][0, 0], atol=1e-9)
    assert abs(forces[True][0] - forces[False][0]) > 0.01
    # A fin under water, level: the wave's water coming up at it lifts it.
    lift = {}
    for on in (True, False):
        fluids = MujocoFluids(model, surfaces=[Surface(site="fin", chord=0.3, span=1.0, fluid_medium=WATER)], water=SWELL, settings=Settings(wave_motion=on),
                              current=(-1.0, 0.0, 0.0))
        data = mujoco.MjData(model)
        data.time = 3.0  # before the next crest: the water rises
        mujoco.mj_forward(model, data)
        for _ in range(100):  # (the lift is smoothed over 0.1 s)
            fluids.apply(data)
        lift[on] = data.xfrc_applied[1, 2]
    assert lift[True] > 5.0 and abs(lift[False]) < 1e-6


def test_many_environments_on_torch_are_each_the_one_on_numpy():
    torch = pytest.importorskip("torch")
    from mjaerohydro import TorchBackend

    backend = TorchBackend()
    trains = sea(0.6, 5.0, spread=40.0, components=12, seed=2)
    water = Water(0.0, trains, backend=backend)
    p = places(40).reshape(4, 10, 3)
    time = np.array([0.0, 1.0, 2.5, 7.0]).reshape(4, 1)
    np.testing.assert_allclose(water.head(backend.array(p), backend.array(time)).numpy(), SEA.head(p, time), atol=1e-12)
    for mine, theirs in zip(water.motion(backend.array(p), backend.array(time)), SEA.motion(p, time)):
        np.testing.assert_allclose(mine.numpy(), theirs, atol=1e-12)
    for mine, theirs in zip(water.at(backend.array(p), backend.array(time)), SEA.at(p, time)):
        np.testing.assert_allclose(mine.numpy(), theirs, atol=1e-12)
