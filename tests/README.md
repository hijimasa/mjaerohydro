# Tests

```bash
python3 -m pytest -q        # the parts that need torch or mujoco are skipped without them
```

| Test | Compared with | Agreement |
|---|---|---|
| `test_aero_golden.py` | a C++ implementation of the same aerodynamics: 15 set-ups x 2 flights x 50 steps (quasi-steady, blade elements with each induced velocity model, unsteady effects, flap, in water, medium by the water's surface) | 1e-14 of the force |
| `test_hydro_golden.py` | the same for the water: 13 set-ups x 2 moves x 60 steps (box, sphere, cylinder, mesh; waves; into and out of the water's box; each part of the resistance), 400 points of the surface, 100 of the noise | within 1e-9 |
| `test_reference.py` | a boat (8 s) and a glider (4 s) in the reference simulator | 5e-14 m and 7e-13 m (1e-6 allowed) |
| `test_mujoco.py` | numbers worked out by hand: sinking, rising, pushed, drifting; a wing's lift and drag; surfaces on sites and bodies, floating geoms (box, sphere, cylinder, mesh) | 2e-3 m/s, 2e-3 N |
| `test_aero.py`, `test_hydro.py` | numbers worked out by hand; 4096 environments at once | |
| `test_mjlab.py` | `MjlabFluids` on a stand-in for mjlab's `Simulation` against the CPU side: 3 environments, one reset on the way | 4e-7 of the force in double precision |

All of them run on numpy and on torch (CPU). None has been run on a GPU.

## Where the reference data comes from

The models were first written in C++ for a simulator on MuJoCo that is not public (from the
works named in [NOTICE](../NOTICE)). This package is the same calculation in Python, and the
files here are what that C++ gave:

- `golden/aero.json.gz`, `golden/hydro.json.gz`: its inputs and outputs, step by step, for
  made-up flights and moves. They hold the set-ups as well, so the tests need nothing else.
- `reference/`: the MuJoCo models of two robots (`*.xml`; `robots.py` says what on them is a
  wing and what floats), and where that simulator had them over time (`trajectories.json`: wind (5, 2, 0) m/s,
  current (0.3, -0.1, 0) m/s, water at z = 50 m with waves).

The files are fixed. A change of a model here that is meant to change its answers has to
change them too, and say so: they are what ties this package to the implementation it was
checked against.
