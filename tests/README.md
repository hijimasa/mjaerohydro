# Tests

```bash
python3 -m pytest -q        # the parts that need torch or mujoco are skipped without them
```

| Test | Compared with | Agreement |
|---|---|---|
| `test_aero_golden.py` | a C++ implementation of the same aerodynamics: 8 set-ups x 2 flights x 50 steps (quasi-steady, blade elements with the momentum model, the Wagner lag, flap, in water, medium by the water's surface) | 1e-14 of the force |
| `test_lifting_line.py` | lifting line theory: an elliptic wing's lift, downwash and induced drag; a rectangular wing against Glauert's figures; no roll in level flight, roll damping, the wake's delay; through the stall to a flat plate broadside; no limit of speed | 1 to 2 % |
| `test_hydro_golden.py` | the same for the water: 13 set-ups x 2 moves x 60 steps (box, sphere, cylinder, mesh; waves; into and out of the water's box; each part of the resistance), 400 points of the surface, 100 of the noise | within 1e-9 |
| `test_added_mass.py` | a thin plate's added mass: its size, along the normal only, at the middle of the chord, a gust, pitching; a body lighter than the water it takes along | 1e-9; 10 % in MuJoCo |
| `test_turning_surface.py` | a wing in one piece that turns: rolling in flight and turning about its normal against the lifting line, how the lift is spread along the span, spinning in still air against numbers worked out by hand; elements without induced velocities against the wing in one piece, and with twist and a narrowing chord against the lifting line | 1 to 2 %; 1e-9 in still air |
| `test_pitching_surface.py` | a wing that turns about its span: in flight against thin aerofoil theory (the flow at three quarters of the chord, the force of the rate), on the lifting line, spinning in still air and broadside against the drag of each place worked out by hand | 1 %; 0.5 % in still air |
| `test_implicit.py` | a glider thrown into water: steps of 2 ms against steps of 0.2 ms; forces held for ten steps; with the water it takes along; all in water; in air against the forces of the moment; a plate sinking at the speed its weight is met at; a surface fixed to the world | 3 % of the speed, 2 cm; 0.4 % in air; 1e-3 |
| `test_form_drag.py` | the water's pressure on the faces of a floating shape: the areas a box, a sphere, a cylinder and a mesh show; sinking, coasting, going aslant and spinning against numbers worked out by hand; a cube edge on against the measured drag; the lift of a tilted bottom; half out of the water; a body an eighth of the water's weight thrown in at 11 m/s; the water a sphere, a long cylinder and a thin plate take along; a body pushed with it; what hits the water left with m / (m + m_a) of its speed (von Karman), and not pushed out again; the skin a shape has and the friction on it (a hull along and across, half under, a cylinder, a sphere, laminar, turning); a slab drifting in the wind at the speed the air and the water balance at; the waves a heaving and a rolling slab makes against the sum over its waterplane worked out by hand, and against the formulas of a small body in long waves; none from what is all under; a bobbing and rocking slab coming to rest; the wave resistance of a hull against Michell's integral at five speeds, its humps and hollows, a sphere far under against Havelock's doublet, any course, and the limit of what the water's surface can carry (a blunt hull at it, a thin one and a sphere below it) | 1e-9 m/s (1e-6 where it turns) |
| `test_switches.py` | what `Settings` lets be left out: a pushed slab without the wave resistance goes at the speed the pressure on its bow lets it, and slower with it; a dropped slab bobs for longer without the waves it makes; the wind does not move a float without the air on it; what is under water is not changed | 2 % of the speed; 1e-9 m/s; 1e-12 |
| `test_propeller.py` | propellers and rotors: the sections; standing still against the rotor formula of blade elements and momentum; the power against momentum's least; no thrust at the speed of the pitch; the efficiency against Froude's; what goes through the disc in every state; density and speed; turning the other way and backwards; a flow from the side; any attitude; one that does not turn; the share of the disc under water; in MuJoCo: four rotors hold a body up, turn and tip it, a propeller on a hinge, notes; torch against numpy | 3 % of the thrust; 1e-9 N |
| `test_waves.py` | trains of waves: their length and speed; the pressure's fall against the water's acceleration (Euler), and that against du/dt + (u grad) u, no divergence; the particles' circles; far down and at the surface; a sea's height; the force on a small body under a wave (Froude and Krylov) and without the water's motion; in MuJoCo: a body as dense as water goes round with the water, a slab afloat rides the wave and is carried on as the water is, a propeller and a fin meet the wave's water; torch against numpy | 1e-7 m/s2; 1 % and 2 % of the circle; 0.5 % of the force |
| `test_mujoco.py` | numbers worked out by hand: sinking, rising, pushed, drifting; a wing's lift and drag; surfaces on sites and bodies, floating geoms (box, sphere, cylinder, mesh) | 2e-3 m/s, 2e-3 N |
| `test_aero.py`, `test_hydro.py` | numbers worked out by hand; 4096 environments at once | |
| `test_buoyancy.py` | the water's pressure summed over a shape's skin: a box at any attitude and on its corner, a heeled box against the wall-sided formula, a spherical cap, a lying and a standing cylinder, a wedge as a mesh (and inside out), water that slopes | 1e-8 N; 0.1 to 0.2 % a sphere, 0.3 % a cylinder; 5 % on a wave |
| `test_mjlab.py` | `MjlabFluids` on a stand-in for mjlab's `Simulation` against the CPU side: 3 environments, one reset on the way | 4e-7 of the force in double precision |

All of them run on numpy and on torch (CPU). None has been run on a GPU.

## Where the reference data comes from

The models were first written in C++ for a simulator on MuJoCo that is not public (from the
works named in [NOTICE](../NOTICE)). This package is the same calculation in Python, and the
files here are what that C++ gave:

- `golden/aero.json.gz`, `golden/hydro.json.gz`: its inputs and outputs, step by step, for
  made-up flights and moves. They hold the set-ups as well, so the tests need nothing else.
- `reference/`: the MuJoCo models of two robots (`*.xml`; `robots.py` says what on them is a
  wing and what floats).

These things here are not as in that C++, on purpose, because it was wrong there:

- What floats meets the water's pressure on its faces, 1/2 rho cd A |u_n| u_n along their
  normals, by its shape and by what of it is under. (There it was slowed by 1 a second of its
  momentum whatever its shape - a 4 kg cube sank at 4.9 m/s for 0.97 - and a 'hydrodynamic' one
  was pushed along the water's normal by a rule of thumb, c1 v + c2 v2 on a voxel's face, up
  even when it went level, and its slam was that rule's too, by a greatest acceleration.
  Here a body takes water along by its shape, and the slam is what it gives that water as it
  goes under. Its friction was on a voxel's face (2 m2 for a cube of 1 m, which has 4 m2 along
  its motion), and the air on what is above the water had a drag coefficient of 0.1 on that
  face; here both go by the shape's faces. And nothing there took the motion of a bobbing body away
  but that damping; here the waves it makes do, and a body that goes along has its wave
  resistance.) There is no C++ of this: it is tested against numbers worked out
  by hand. The trajectory of a boat in that simulator and the golden file's figures of the
  resistance, which this changes, are no longer compared.
- The buoyancy is the water's pressure summed over the shape's skin, cut exactly at the water's
  surface. (There a shape was eight voxels, each pushing up by how far it was under and leaning
  to the water's normal: a box's waterplane had three quarters of its second moment.) The
  golden file's buoyancy is no longer compared; how its shapes are cut into voxels, its water
  and what is in the water's box are.

- Nothing holds the forces back. (There the forces were worked out twice a step and averaged,
  the turning and the vertical force smoothed over 0.1 s, the coefficients kept from changing
  by more than 5 a second, the forces faded to a fifth past the stall, and the speeds bounded
  at 100 m/s and 10 rad/s.) The golden file comes from the C++ with all of these off.
- The added mass is a thin plate's. (There it held against any change of the flow, with the
  wrong sign, and was added to the world's forces in the surface's axes.) There is no C++ of
  this: the golden file has the unsteady set-ups without it.
- The forces of a surface are their mean over the time they are held for, with the body giving
  way to them, and the fluid it takes along is mass of the body. (There they were those of the
  moment, which in water throws a body out again.) The torque is about the centre of mass of the
  rigid group the surface is on, where it is applied (there about the whole robot's). The golden
  file has the surfaces alone, which this does not change.
- The bodies' places and speeds are worked out before the forces. (There they were what the last
  step left, a step old; `test_reference.py` asks for that, to compare.)
- A wing in one piece that turns has the flow of each place along its span. (There it had the
  flow of its middle, and nothing held it against rolling.) The golden file comes from the C++
  with this added.
- A wing that turns about its span is held as thin aerofoil theory says, and past the stall by
  the drag of each place of its chord. (There it had the flow of its origin, and nothing but
  the lift's change held it.) The golden file comes from the C++ with this added.
- The lift of a wing in elements is at the quarter of the chord, and a wing in one piece or in
  elements has the camber's and the flap's moment. (There the elements' lift was at the middle
  of the chord, and a wing with no lift had no moment.) The golden file comes from the C++ with
  this changed.
- A wing in elements without induced velocities is a finite wing as the wing in one piece is.
  (There its elements had the slope of the finite wing but no drag of the lift, an even load
  along the span and nothing between them.) There is no C++ of this: it is tested against the
  wing in one piece and the lifting line, and the golden file has no such set-up any more.
- The lift is square to the flow. (There it was along the surface's normal, which makes drag of
  lift: 2 N of 25 N at 5 degrees.) The golden file comes from the C++ with this changed too.
- A wing in elements with induced velocity is a lifting line. (There the loss towards the tip
  ran from one end of the span to the other: a wing in level flight was rolled and lifted
  about half.) There is no C++ of this: it is tested against the theory, and the golden file
  and the trajectories leave out what depends on it (the glider, the boat's sail).

The files are fixed. A change of a model here that is meant to change its answers has to
change them too, and say so: they are what ties this package to the implementation it was
checked against.
