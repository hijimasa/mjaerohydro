"""The surfaces against what a C++ implementation of the same models answers to the same
flights, step by step: tests/golden/aero.json.gz (see tests/README.md)."""
import numpy as np
import pytest

from conftest import golden
from mjaerohydro.aero import AeroSurfaces, SurfaceSpec

DATA = golden("aero")
CASES = {c["name"]: c for c in DATA["cases"]}
DT = DATA["dt"]
TOLERANCE = 1e-9  # of the size of the answer, and 1e-9 N on top


def spec_of(case):
    return SurfaceSpec(**case["spec"])


def stacked(runs, step, key):
    """(B, S, ...) of a step: runs[b][s] is a run of the golden file."""
    return np.array([[run[step][key] for run in env] for env in runs])


def play(backend, cases, runs, steps=None, surfaces=None):
    """Steps the surfaces through runs[b][s] and returns what they answer and what the C++
    answered: (steps, B, S, 3) each, forces and torques."""
    first = cases[0]
    surfaces = surfaces or AeroSurfaces([spec_of(c) for c in cases], first["controller_density"], num_envs=len(runs),
                                        backend=backend)
    xp = backend
    got, want = [], []
    for i in range(steps or len(runs[0][0])):
        if any(c["uses_submersion"] for c in cases):
            surfaces.set_submersion(stacked(runs, i, "submersion"))
        if any(c["uses_flap"] for c in cases):
            surfaces.set_flap_angle(stacked(runs, i, "flap"))
        arrays = {k: xp.array(stacked(runs, i, k)) for k in ("velocity", "forward", "left", "up", "relative", "angular")}
        force, torque = surfaces.step(arrays["velocity"], arrays["forward"], arrays["left"], arrays["up"], arrays["relative"],
                                      DT, arrays["angular"], wind=first["wind"], current=first["current"])
        got.append((xp.to_numpy(force), xp.to_numpy(torque)))
        want.append((stacked(runs, i, "force"), stacked(runs, i, "torque")))
    return np.array(got), np.array(want), surfaces


def close(got, want):
    scale = np.abs(want).max(axis=-1, keepdims=True)
    worst = np.abs(got - want) / (TOLERANCE * scale + 1e-9)
    assert worst.max() <= 1.0, f"off by {np.abs(got - want).max():.3e} at {np.unravel_index(worst.argmax(), worst.shape)}"


@pytest.mark.parametrize("name", list(CASES))
def test_a_surface_answers_as_the_cpp_does(backend, name):
    case = CASES[name]
    got, want, _ = play(backend, [case], [[case["runs"][0]]])
    assert np.abs(want).max() > 1.0  # the flight does load the surface
    close(got, want)


@pytest.mark.parametrize("name", list(CASES))
def test_environments_are_worked_out_apart(backend, name):
    case = CASES[name]
    got, want, _ = play(backend, [case], [[run] for run in case["runs"]])
    close(got, want)


def groups():
    """The cases that can be the surfaces of one robot: same controller density, same wind."""
    found = {}
    for c in DATA["cases"]:
        key = (c["controller_density"], tuple(c["wind"]), tuple(c["current"]))
        found.setdefault(key, []).append(c)
    return [g for g in found.values() if len(g) > 1]


@pytest.mark.parametrize("group", groups(), ids=lambda g: "+".join(c["name"] for c in g))
def test_surfaces_of_different_kinds_on_one_robot(backend, group):
    # Quasi-steady ones beside ones in elements, of different models and numbers of elements.
    got, want, _ = play(backend, group, [[c["runs"][b] for c in group] for b in range(2)])
    close(got, want)


@pytest.mark.parametrize("name", ["elements_none_unsteady", "elements_momentum_unsteady"])  # the ones that remember
def test_reset_starts_an_environment_afresh(backend, name):
    case = CASES[name]
    runs = [[run] for run in case["runs"]]
    _, _, surfaces = play(backend, [case], runs, steps=20)
    surfaces.reset(env_ids=[1])
    # Environment 1 flies its flight again from the start and answers as the first time.
    got, want, _ = play(backend, [case], [[case["runs"][1]], [case["runs"][1]]], steps=20, surfaces=surfaces)
    close(got[:, :, 1], want[:, :, 1])
    assert np.abs(got[:, :, 0] - want[:, :, 0]).max() > 1e-6  # environment 0 went on from where it was
