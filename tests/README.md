# Tests

```bash
python3 -m pytest -q        # the parts that need torch or mujoco are skipped without them
```

| Test | Compared with | Agreement |
|---|---|---|
| `test_aero_golden.py` | a C++ implementation of the same aerodynamics: 10 set-ups x 2 flights x 50 steps (quasi-steady, blade elements without induced velocity and with the momentum model, the Wagner lag, flap, in water, medium by the water's surface) | 1e-14 of the force |
| `test_lifting_line.py` | lifting line theory: an elliptic wing's lift, downwash and induced drag; a rectangular wing against Glauert's figures; no roll in level flight, roll damping, the wake's delay; through the stall to a flat plate broadside; no limit of speed | 1 to 2 % |
| `test_hydro_golden.py` | the same for the water: 13 set-ups x 2 moves x 60 steps (box, sphere, cylinder, mesh; waves; into and out of the water's box; each part of the resistance), 400 points of the surface, 100 of the noise | within 1e-9 |
| `test_added_mass.py` | a thin plate's added mass: its size, along the normal only, at the middle of the chord, a gust, pitching; a body lighter than the water it takes along | 1e-9; 10 % in MuJoCo |
| `test_reference.py` | a boat on waves in wind and current (8 s) in the reference simulator | 3e-14 m (1e-6 allowed) |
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
  wing and what floats), and where that simulator had the boat, without its sail, over time (`trajectories.json`: wind (5, 2, 0) m/s,
  current (0.3, -0.1, 0) m/s, water at z = 50 m with waves).

Two things here are not as in that C++, on purpose, because it was wrong there:

- Nothing holds the forces back. (There the forces were worked out twice a step and averaged,
  the turning and the vertical force smoothed over 0.1 s, the coefficients kept from changing
  by more than 5 a second, the forces faded to a fifth past the stall, and the speeds bounded
  at 100 m/s and 10 rad/s.) The golden file comes from the C++ with all of these off.
- The added mass is a thin plate's. (There it held against any change of the flow, with the
  wrong sign, and was added to the world's forces in the surface's axes.) There is no C++ of
  this: the golden file has the unsteady set-ups without it.
- The lift is square to the flow. (There it was along the surface's normal, which makes drag of
  lift: 2 N of 25 N at 5 degrees.) The golden file comes from the C++ with this changed too.
- A wing in elements with induced velocity is a lifting line. (There the loss towards the tip
  ran from one end of the span to the other: a wing in level flight was rolled and lifted
  about half.) There is no C++ of this: it is tested against the theory, and the golden file
  and the trajectories leave out what depends on it (the glider, the boat's sail).

The files are fixed. A change of a model here that is meant to change its answers has to
change them too, and say so: they are what ties this package to the implementation it was
checked against.
