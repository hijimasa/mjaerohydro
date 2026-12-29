"""The water against what a C++ implementation of the same models answers to the same moves,
step by step: tests/golden/hydro.json.gz (see tests/README.md)."""
import numpy as np
import pytest

from conftest import golden
from mjaerohydro.buoyancy import BuoyancySpec, FloatingBodies, HydroParameters, Shape, prepare
from mjaerohydro.water import Extent, WaterSurface, Waves, perlin_noise

DATA = golden("hydro")
CASES = {c["name"]: c for c in DATA["cases"]}
DT = DATA["dt"]
TOLERANCE = 1e-9  # of the size of the answer, and 1e-9 on top


def spec_of(case):
    shape = Shape(**{**case["shape"], "size": tuple(case["shape"]["size"])})
    return prepare(BuoyancySpec(shape=shape, hydro=HydroParameters(**case["hydro"]), **case["spec"]))


def water_of(case, backend):
    return WaterSurface(case["level"], Waves(**case["waves"]), Extent(**case["extent"]), backend=backend)


def close(got, want, what=""):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    scale = np.abs(want).max(axis=-1, keepdims=True) if want.ndim else np.abs(want)
    worst = np.abs(got - want) / (TOLERANCE * scale + 1e-9)
    assert worst.max() <= 1.0, f"{what} off by {np.abs(got - want).max():.3e}"


def play(backend, cases, runs, bodies=None, steps=None):
    """The links of cases[l] moved as runs[b][l] says; what they answer, step by step,
    against what the C++ answered. All the cases have the same water."""
    xp, first = backend, cases[0]
    water = water_of(first, backend)
    bodies = bodies or FloatingBodies([spec_of(c) for c in cases], num_envs=len(runs), backend=backend)
    mass = xp.array([c["mass"] for c in cases])
    get = lambda i, key: np.array([[run[i][key] for run in env] for env in runs])
    for i in range(steps or len(runs[0][0])):
        time = xp.array(get(i, "time")[:, :1, None])  # one clock an environment
        position, centre = xp.array(get(i, "position")), xp.array(get(i, "centre"))
        R = xp.array(get(i, "R").reshape(len(runs), len(cases), 3, 3))
        lowest, highest = bodies.bounds(position, R)
        close(xp.to_numpy(lowest), get(i, "lowest"), "lowest")
        close(xp.to_numpy(highest), get(i, "highest"), "highest")
        close(xp.to_numpy(lowest)[..., 2], get(i, "lowest_point"), "lowest point")
        level, normal = water.at(position, time[..., 0])
        close(xp.to_numpy(level), get(i, "level"), "level")
        close(xp.to_numpy(normal), get(i, "normal"), "normal")
        reaches = water.reaches(lowest, highest)
        assert (xp.to_numpy(reaches) == get(i, "reaches")).all()
        inside = bodies.presence(reaches, lowest[..., 2], level)
        assert (xp.to_numpy(inside) == get(i, "in")).all(), f"in the water or not, step {i}"
        points, forces, submerged = bodies.compute(mass, position, R, water, time, first["water_density"], 9.81)
        close(xp.to_numpy(submerged), get(i, "submerged"), "submerged")
        close(xp.to_numpy(bodies.damping(submerged)), get(i, "damping"), "damping")
        close(xp.to_numpy(xp.sum(forces, 2)), get(i, "buoyancy_force"), "buoyancy")
        close(xp.to_numpy(xp.sum(xp.cross(points - centre[:, :, None, :], forces), 2)), get(i, "buoyancy_torque"), "buoyancy's torque")
        force, torque = bodies.hydrodynamics(mass, position, R, centre, xp.array(get(i, "velocity")), xp.array(get(i, "angular")), water,
                                             time, DT, in_water=inside, wind=first["wind"], current=first["current"])
        close(xp.to_numpy(force), get(i, "hydro_force"), f"resistance, step {i},")
        close(xp.to_numpy(torque), get(i, "hydro_torque"), f"resistance's torque, step {i},")
    return bodies


@pytest.mark.parametrize("name", list(CASES))
def test_the_shape_is_cut_as_the_cpp_cuts_it(name):
    case = CASES[name]
    spec = spec_of(case)
    assert abs(spec.geometric_volume - case["geometric_volume"]) < 1e-12
    np.testing.assert_allclose(spec.voxel_size, case["voxel_size"], atol=1e-12)
    assert len(spec.voxels) == len(case["voxels"])
    np.testing.assert_allclose(np.array(spec.voxels).reshape(-1, 3), np.array(case["voxels"]).reshape(-1, 3), atol=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_a_link_answers_as_the_cpp_does(backend, name):
    case = CASES[name]
    play(backend, [case], [[run] for run in case["runs"]])  # two environments, each its own move


def groups():
    """The cases that can be the links of one robot: in the same water."""
    found = {}
    for c in DATA["cases"]:
        key = repr((c["level"], c["water_density"], c["waves"], c["extent"], c["wind"], c["current"]))
        found.setdefault(key, []).append(c)
    return [g for g in found.values() if len(g) > 1]


@pytest.mark.parametrize("group", groups(), ids=lambda g: "+".join(c["name"] for c in g))
def test_links_of_different_shapes_on_one_robot(backend, group):
    play(backend, group, [[c["runs"][b] for c in group] for b in range(2)])


def test_reset_starts_an_environment_afresh(backend):
    case = CASES["lifted_out"]
    bodies = play(backend, [case], [[run] for run in case["runs"]])  # both lifted out by now
    bodies.reset(env_ids=[1])
    # Environment 1 moves again from the start and answers as the first time; environment 0,
    # put back at the start without a reset, would still have its last step's memory.
    play(backend, [case], [[case["runs"][1]]], bodies=_only(bodies, 1, backend), steps=30)


def _only(bodies, env, backend):
    """The state of one environment, as a set of bodies of its own."""
    alone = FloatingBodies(bodies.specs, num_envs=1, backend=backend)
    alone.state = {key: value[env:env + 1] for key, value in bodies.state.items()}
    return alone


def test_the_surface_by_itself(backend):
    xp = backend
    water = WaterSurface(0.3, backend=backend)
    samples = DATA["surface"]
    level, normal = water.at(xp.array([s["point"] for s in samples]), xp.array([s["time"] for s in samples]))
    want = np.array([s["level"] for s in samples])
    assert (np.abs(want - 0.3) > 1e-3).sum() > 100 and (want == 0.3).sum() > 50  # on the waves, and beyond them
    close(xp.to_numpy(level), want)
    close(xp.to_numpy(normal), [s["normal"] for s in samples])


def test_perlin_noise():
    for x, y, want in DATA["perlin"]:
        assert abs(perlin_noise(x, y) - want) < 1e-12
