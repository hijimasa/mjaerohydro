# mjaerohydro

[日本語](README.ja.md)

Aerodynamic surfaces, buoyancy and the water's resistance for robots in [MuJoCo](https://mujoco.org),
for many environments at once.

- **Wings and fins**: lift, drag and stall after Khan and Nahon (2015), in one piece or in blade
  elements along the span. A wing in elements is a lifting line (Prandtl): its downwash, the fall
  of the lift towards the tips and the induced drag come out of it. Unsteady effects (Wagner lag,
  added mass). In air, in water, or by where the water's surface is.
- **Floating and sinking**: the water's pressure on a geom's skin, summed over what of it is under
  water - the weight of the water displaced, where it acts, and how the body rights itself; level
  water or waves; wind and current.
- **The water's resistance**: the pressure on the faces of what moves through it, the water it takes along (with the slam of what hits the water), the waves a bobbing or rocking body makes and the wave resistance of one that goes along, friction on the wetted skin (ITTC 1957), and the
  air on what is above the water.
- **Propellers and rotors**: thrust and torque from the blades' shape (blade elements and
  momentum), in air and in water, going ahead, standing still, coming down or turned backwards; with
  a flow from the side, the force that holds a rotor back and the moment that tips it.
- **Waves that move the water**: trains of waves as deep water makes them, or a sea from its
  significant height and period; under them the water goes round and the pressure fades with the
  depth, so that bodies ride them as the water does.
- **Batched**: every array has the environments first. The same code runs on numpy and on torch,
  on a CPU or a GPU.

Surfaces and floating shapes are named by the model's own sites, geoms and bodies; nothing is added
to the MJCF. These are *not* MuJoCo's built-in fluid forces (the ellipsoid model of
`<option density viscosity>`), and they do not need them: the forces are worked out here and written
to `xfrc_applied`.

| Wings | Water |
|---|---|
| ![A glider beside the same body without wings](docs/aero.gif) | ![Shapes of different densities dropped into water](docs/hydro.gif) |
| Thrown level at 12 m/s from 30 m: with wings (white) it glides 81 m in 7 s and is still 23 m up; without (red) it is on the ground after 3 s. [examples/glider.py](examples/glider.py) | Densities of 0.3, 0.6, 0.9 and 2 of the water's: the lighter, the higher it floats, the last sinks; a current of 0.15 m/s carries the floating ones along. [examples/floating.py](examples/floating.py) |

| Propellers | Waves |
|---|---|
| ![A boat driven by a propeller and a quadrotor over it](docs/propeller.gif) | ![Two floats and a body under water in a wave](docs/waves.gif) |
| A boat driven across a sea by its propeller at 900 turns a minute: 5.1 m in 10 s. Over it a quadrotor that hovers, turns its rotors 3 % faster for two seconds and comes to rest 1.5 m higher: the air it climbs through takes the thrust back. [examples/propellers.py](examples/propellers.py) | A wave 0.4 m high and 9.8 m long. The two floats ride it; the body as dense as water goes round under it as the water does (its path is drawn: 0.12 m up and down, the water's circle there 0.13 m) and is carried on with it, 0.21 m in 10 s. [examples/waves.py](examples/waves.py) |

## Status

Version 0.9.0. It is not 1.0 because it has not been run on a GPU nor against mjlab itself; all else below has.

| Part | State |
|---|---|
| The models (`aero.py`, `water.py`, `buoyancy.py`) | agree with a C++ implementation of the same to 1e-14 (aerodynamics, but for the lifting line) and within 1e-9 (water, but for the drag of the form) |
| The lifting line | agrees with the theory: an elliptic wing's lift, downwash and induced drag within 2 %, a rectangular wing's within 1 % of Glauert's figures (48 elements; 6 elements: 2 % and 3 %) |
| MuJoCo on the CPU (`mujoco.py`) | bodies sink, rise, coast, spin and drift as worked out by hand (a sinking cube's speed to 1e-9 m/s) |
| Propellers (`propeller.py`) | agree with blade elements and momentum for a rotor standing still (thrust within 3 %) and stay within what momentum allows; not compared with a measured propeller |
| Trains of waves (`water.py`) | the pressure's fall is the water's acceleration to 1e-9; a body as dense as water goes round with the water (within 1 %), a float is carried on as the water is |
| mjlab (`mjlab.py`) | **experimental: never run against mjlab.** Written from mjlab 1.6.0's source; tried only on a stand-in (below) |
| GPU | not run. torch on the CPU is |

## Install

```bash
git clone https://github.com/hijimasa/mjaerohydro && cd mjaerohydro
pip install -e .                     # numpy only
pip install -e ".[torch,mujoco,test]"
```

Or without the clone, a release as it is:

```bash
pip install "git+https://github.com/hijimasa/mjaerohydro@v0.9.0"
```

Python 3.10 or later, and a pip that is not old. The pip that comes with Ubuntu 22.04 (22.0.2) says
`Successfully installed UNKNOWN-0.0.0` and installs nothing: bring it up to date first, and install
again.

```bash
python3 -m pip install -U pip
```

## Use

```xml
<body name="glider" pos="0 0 20">
  <freejoint/>
  <geom name="hull" type="box" size="0.4 0.1 0.05" mass="2"/>
  <site name="wing" pos="0.05 0 0.03"/>            <!-- x: the chord, ahead; y: the span, to the left; z: the normal -->
  <site name="tail" pos="-0.4 0 0.03" euler="0 12 0"/>   <!-- 12 degrees nose down: it holds the nose up -->
  <site name="fin" pos="-0.4 0 0.1" euler="90 0 0"/>
</body>
```

```python
import mujoco
from mjaerohydro import AIR, Float, Surface, Water
from mjaerohydro.mujoco import MujocoFluids

model = mujoco.MjModel.from_xml_path("glider.xml")
data = mujoco.MjData(model)
fluids = MujocoFluids(
    model,
    surfaces=[Surface(site="wing", chord=0.3, span=1.6, zero_lift_aoa=-3.0, fluid_medium=AIR),
              Surface(site="tail", chord=0.15, span=0.5, fluid_medium=AIR),
              Surface(site="fin", chord=0.15, span=0.3, fluid_medium=AIR)],
    floats=[Float(geom="hull", density=0.4, hydrodynamic=True)],
    water=Water(0.0), wind=(3.0, 0.0, 0.0), current=(0.2, 0.0, 0.0))
print(fluids.notes)             # what was left out, and why

data.qvel[0] = 10.0             # thrown level at 10 m/s
mujoco.mj_forward(model, data)
for _ in range(10000):
    fluids.apply(data)          # before every mj_step: adds to xfrc_applied (and takes its last addition out)
    mujoco.mj_step(model, data)
```

This one glides 130 m down from 20 m, lands on the water and floats.

### `Surface`: a wing or a fin

Attached to a `site`, a `geom` or a `body` (one of them), whose frame is the surface's: x ahead along
the chord, y to the left along the span, z up along the normal. `origin_xyz` and `origin_quat` shift and
turn it from there.

| | Default | |
|---|---|---|
| `chord`, `span` | 1, 1 | [m]. The aspect ratio is span^2 / area (span / chord; with `taper_ratio` in elements, span / the mean chord) unless `auto_aspect_ratio=False` and `aspect_ratio` |
| `lift_slope` | 6.28 | of the section [1/rad]; corrected for the aspect ratio |
| `zero_lift_aoa` | 0 | [deg] |
| `stall_angle_high_air`, `_low_air`, `_high_water`, `_low_water` | 15, -15, 12, -12 | [deg] |
| `skin_friction_air`, `_water` | 0.02, 0.01 | |
| `fluid_medium` | `AUTO` | `AIR`, `WATER`, or `AUTO`: by how far the surface is under the water's surface |
| `air_density`, `water_density` | 1.225, 1027 | [kg/m3] |
| `flap_fraction`, `max_flap_angle` | 0, 50 | the flap's share of the chord; moved with `fluids.fluids.set_flap_angle(radians)` |
| `num_elements` | 1 | above 1: blade elements along the span, each meeting the flow of its own place (a rolling wing is damped, a yawing one rolls) |
| `induced_velocity_model` | `PRANDTL` | of the elements. `PRANDTL`: a lifting line, for a wing (the site at the middle of the span). `SIMPLE_WAKE`: the same, its downwash 0.15 s behind. `NONE`: no downwash; the lift slope is the finite wing's, as in one piece. `MOMENTUM`: momentum theory, for a rotor |
| `taper_ratio`, `twist_root`, `twist_tip` | 1, 0, 0 | of the blade elements; twist in [deg] |
| `enable_unsteady_effects` | `False` | with `enable_wagner_lag`, `wagner_time_constant`, `enable_added_mass`, `added_mass_coefficient` |

### `Float`: a shape that floats or sinks

The shape is that of the `geom` named, or of the first geom of the `body` named: a box, a sphere, a
cylinder or a mesh. It displaces, all under water:

| `mode` | |
|---|---|
| `FROM_DENSITY` (default) | the body's mass / (1000 x `density`): `density` is the body's against water's, 1 neither floats nor sinks |
| `FROM_GEOMETRY` | the geom's own volume |
| `EXPLICIT` | `explicit_volume` [m3] |

The body is the one the geom is on, with the bodies fixed to it. In the water it meets the water's
pressure on its faces: 1/2 rho cd A |u_n| u_n on each pair of faces of area A, against what of the
motion through the water is square to them (u_n) and along their normal - a box and a mesh along
their three axes, a cylinder along its axis and across it, a sphere against the motion. It is taken
at eight parts of the shape as far as each is under, so turning is held as well, what is out of the
water is not, and a bottom that is tilted to the motion lifts. cd is 1.05 for a box, 0.47 for a
sphere, 0.82 and 1.17 for a cylinder end on and side on, 1 for a mesh; `drag_coefficient=` gives
one's own (a streamlined hull: 0.1 or less).

It also takes water along (its added mass): the shape's volume times the factors of the ellipsoid
of its lengths (half its volume for a sphere or a cube, its volume across a long cylinder), by the
share of it that is under. That water holds back as the body speeds up, and as more of the body
goes under it is given the body's motion - the slam of what hits the water, which leaves a body
of mass m with m / (m + m_a) of its speed. Coming out, the body is not pushed.

A body that heaves, rolls or pitches on the water makes waves, and they take its motion away. How
much follows from the force the same waves would put on the body: the damping is
1/2 rho w k e^(-2 k T) times the sum over the patches of its waterplane, two by two, of their areas,
of what the motion lifts them by, and of J0(k r) for the distance r between them - w the frequency
the body swings at by itself in that motion, k = w^2 / g, T its draught. The waves themselves are
not drawn on the water and move nothing else.

A body that goes along leaves a wake, and what the wake carries away is its wave resistance. It is
Havelock's integral over the directions of the wake's waves (for a thin ship: Michell's), with the
shape's voxels as far as they are under for the body's volume, and the body taken to push the
water aside as one of 1 + c of its volume would, c being the water it takes along its course against
its own volume. A hull's bow and stern waves meet, so the resistance has humps and hollows over
the speed; a body far under makes none. It is no more than the water's surface can carry: water
meeting the body at U can rise by U^2 / (2 g) and no higher, and a wave of that height at the bow
and one at the stern, as wide as the body is across its course (W), take rho U^4 W / (8 g). It is
worked out every `hydrodynamics_dt`, for the speed of the moment.

What of the shape is above the water meets the air in the same way as the rest meets the water:
the pressure on its faces, by the air's density and the motion through the air (against the wind).

`hydrodynamic=True` adds the friction of the water on the wetted skin: 1/2 rho cf S |u_t| u_t on
each pair of faces of area S, against what of the motion is along them (a box's four faces along
its motion, not its ends). cf goes by the Reynolds number of the body's speed and its length along
its motion: the ITTC 1957 line above 1e6, Blasius's laminar value below 1e5, from the one to the
other between. `hydro=Hydro(air_density=.., water_viscosity=..)` changes those two.

### `Propeller`: a propeller or a rotor

```xml
<site name="screw" pos="-0.65 0 -0.1" euler="0 90 0"/>   <!-- z: the way it pushes (here along the body's x) -->
```

```python
from mjaerohydro import WATER, Propeller

fluids = MujocoFluids(model, propellers=[Propeller(site="screw", diameter=0.12, pitch=0.1, blades=3, chord=0.035,
                                                   fluid_medium=WATER)], ...)
fluids.set_propeller_speed(2 * math.pi * 15.0)   # [rad/s], one each or one for all; below zero: turned backwards
```

| | Default | |
|---|---|---|
| `site` | | where it is; it pushes along the site's z (or `axis`, in the site's frame) |
| `diameter`, `pitch` | 0.25, 0.12 | [m], as propellers are named (10 x 4.7 inches: 0.254, 0.119). A blade stands at atan(pitch / (2 pi r)) to the disc at the radius r |
| `blades`, `chord` | 2, 0.02 | how many, and how wide a blade is [m] |
| `stations` | `()` | instead of pitch and chord, the blade as measured: `(r / R, chord [m], angle to the disc [deg])` at some radii |
| `hub` | 0.15 | the hub's radius against the propeller's |
| `turns` | 1 | the way it turns to push along its axis: 1 by the right hand about it, -1 the other. The torque on the body is against the turning |
| `fluid_medium` | `AUTO` | `AIR`, `WATER`, or `AUTO`: the water's forces by the share of the disc that is under water, the air's by the rest |
| `joint` | `""` | a hinge about the propeller's axis: the propeller turns as the hinge does, and what holds it back is put on the body that turns (so on whatever drives the hinge). Without, `set_propeller_speed()` |
| `lift_slope`, `zero_lift_aoa`, `stall_angle`, `drag_coefficient` | 2 pi, 0, 12, 0.015 | the blades' sections: [1/rad], [deg] (below zero for an arched section), [deg], and the drag below the stall |

Each blade is cut into pieces along its radius, each a wing section in the flow it meets; what the
propeller itself draws through the disc follows, ring by ring, from the thrust being what the flow
through the ring gains (Glauert), with Prandtl's loss at the tips and the swirl from the torque. A
flow from the side is met by the blade that goes against it more than by the other: the thrust
rises, a force holds the disc back and a moment tips it. All of this is worked out once for each
propeller, as a table over the directions of the flow (0.6 s), and looked up at every step.

`mjaerohydro.propeller.coefficients(propeller, J)` gives KT and KQ over the advance ratio, as data
sheets do, to compare with one or to find the speed for a thrust: T = KT rho n^2 D^4.

### `Water`, wind and current

`Water(level, waves, Extent(...))`. By default the water is a box 1000 m wide and 8 m deep that
something has to reach into to be in the water; `Extent(bounded=False)` is water without sides or
bottom. The waves are one of two kinds:

- **Trains of waves**, as water makes them: `Wave(height=0.4, period=4.0, direction=0.0)`, a list
  of them, or `sea(significant_height=0.5, peak_period=5.0, direction=0.0, spread=30.0)` - the
  spectrum of Pierson and Moskowitz cut into 24 trains with phases and directions by chance
  (`seed`). Each runs at the speed its length gives it on deep water. Of these the water's own
  motion is known: its particles go round in circles that shrink with the depth, and so does what
  a wave adds to the pressure. Floats, wings and propellers meet the water as it moves
  (`Settings.wave_motion`).
- **A mesh** of 100 m squares about the origin whose corners rise and fall
  (`Waves(height=0.2, speed=1.0, noise_strength=0.1)`): a shape only, with nothing known of the
  water under it. `Waves(enabled=False)` is level water.

`wind` and `current` are the air's and the water's own velocity [m/s], the same everywhere.
`fluids.fluids.wind`, `.current` and `.water` may be set at any time.

### `Settings`

| | Default | |
|---|---|---|
| `aerodynamics_dt`, `hydrodynamics_dt` | 0.02 | [s] how often the aerodynamics and the water's resistance are worked out; held between. The buoyancy is worked out every step |
| `aerodynamics_implicit` | `True` | the forces of the surfaces are their mean over the time they are held for, with the body giving way to them (below). `False`: those of the moment, an eighth of the work and as good in air, wrong in water |
| `water_density` | 1.0 | of the buoyancy, against fresh water's |
| `wave_resistance` | `True` | the resistance of the waves a float makes as it goes along. `False` saves the most work of all; a float then goes too fast by 3 % at a Froude number (speed / √(g length)) of 0.15 and by 10 to 20 % at 0.3 |
| `wave_making` | `True` | the waves a float makes as it heaves, rolls and pitches. `False`: it bobs and rocks for longer (a slab dropped on the water still swings by 5 mm after 8 s, instead of lying still) |
| `float_air_drag` | `True` | the air's pressure on what of a float is above the water. `False`: the wind does not move a float, and the air does not hold it back |
| `wave_motion` | `True` | under trains of waves (`Wave`, `sea()`), the water's own motion and the fading of the waves' pressure with the depth. `False`: the waves are a surface that goes up and down over water that stands still - a float then slides down the waves' fronts and is carried off (some fifteen times faster than the water itself), and a body far under is rocked as if it were at the surface |

The last three are there to save time where it is short: with all three off the floats' forces
take 0.50 ms a step instead of 0.80 ms (one box in MuJoCo), and 35 ms instead of 73 ms for 4096
environments (numpy; the wave resistance counted as a tenth of its 162 ms, for steps of 2 ms).
The buoyancy, the pressure on the faces, the water taken along and the friction stay as they are.

## Many environments

`RobotFluids` is the same thing without a simulator: it takes the bodies' state as arrays named as
MuJoCo names them (`xpos`, `xmat`, `xipos`, `ximat`, `subtree_com`, `cvel`), the environments first, and
returns `(num_envs, nbody, 6)` for `xfrc_applied`. `mujoco.build()` makes one for a model:

```python
import torch
from mjaerohydro import TorchBackend
from mjaerohydro.mujoco import build

backend = TorchBackend("cuda", torch.float32)     # the state has to be on the same device, of the same dtype
fluids, notes = build(model, surfaces, floats, num_envs=4096, backend=backend, water=Water(0.0))
wrench = fluids.wrench(state, time)      # once before every step
fluids.reset(env_ids)                    # where environments start again
```

What may differ from one environment to the next: the state, the time, wind, current and the water's
level. Masses and shapes are the same in all.

### mjlab (experimental)

```python
from mjaerohydro.mjlab import fluid_events
cfg.events.update(fluid_events(entity="robot", surfaces=[...], floats=[...], water=Water(0.0)))
```

Names are the entity's own (`"wing"`, not `"robot/wing"`).

Never run against mjlab: it was written on a machine mjlab does not install on. What is tested is
`MjlabFluids` on a stand-in for mjlab's `Simulation` that holds MuJoCo's own state as torch tensors
(three environments, one reset on the way): the forces are the CPU side's, within 4e-7 in double
precision. mjlab works in single precision; there the difference was up to 1e-3 of the force for a
boat and 3e-5 for a glider. Not tested: the names used of mjlab itself and that an event of mode
`"step"` is the right place. Expect to fix something there on the first run.

By mjlab's making, the forces are worked out once in an environment's step and held over its physics
steps, the buoyancy too (a light body may bob more), and they are written to `xfrc_applied` in the
place of what other terms wrote for the same bodies. The data is taken as the simulation has it:
it should be of the moment (after a `forward()`), not what a step left behind.

## Good to know

- A body bobbing on the water comes to rest by the waves it makes (a cube dropped from 0.3 m
  moves less than 1 mm after 10 s; without them it was 1.5 cm). Those waves are taken at the one
  frequency the body swings at by itself, with its waterplane in up to four patches: right for
  a body left to itself, rough for one that waves or a motor move at another frequency. The
  waves of a body that goes to and fro are not in it.
- The wave resistance is the linear theory's as far as that holds: a hull 4 x 1 m, 0.5 m deep,
  has Michell's integral to 2e-4, a sphere far under Havelock's to 2 %. A blunt bow asks of that
  theory waves four times as high as water can rise, and gets the limit instead: the same hull
  at 2 m/s 204 N for 1351 N (the pressure on its face: 1050 N), a slab 0.6 m square at 0.8 m/s
  3 N for 30 N (10 N). At the limit the true value is near it, not known better than to a factor
  of about two: breaking waves take their share too. A hull 0.1 m wide keeps Michell's value from
  a Froude number of 0.3 on. Below a Froude number of 0.08 the sum over the wake's directions is
  too coarse (the resistance is next to nothing there). It costs 0.3 ms for one environment and 0.17 s
  for 4096 environments (one float, numpy), every `hydrodynamics_dt`.
- The water taken along is that of an ellipsoid of the shape's lengths with the shape's volume: a
  cube takes half its volume (measured: about 0.7), a thin square plate 0.64 of its side cubed
  (0.45). It is taken at the middle of what is under, without the water a long body takes along
  as it turns about its own middle. The slam is spread over the time the shape takes to go under
  (a flat bottom on flat water is hit harder and shorter; what it loses is the same).
- The pressure on a face goes with the square of what meets it square: a cube edge on has a drag
  coefficient of 0.74 (measured: 0.80), and a flat bottom at a small angle to its motion is lifted
  less than a planing hull is (whose lift goes with the angle itself).
- The friction is small beside the pressure for a blunt shape (a cube sinking at 1 m/s: 0.3 N of
  21 N); it is what holds a slender hull with a small `drag_coefficient`. The skin is that of the
  shape (box, cylinder, sphere, mesh) as far as it is under, not of a hull's lines.
- A cube of half the water's density does not float upright (it settles on an edge), as in a real
  tank.
- The water's pressure and the water taken along are those of the motion at the step's end (under it and all else that acts),
  so a body much lighter than the water it moves is stopped within a step and not thrown back.
- One environment costs about as much as a thousand. Working out the forces of four surfaces (one
  of them in six elements) takes 9 ms for one robot with numpy, 1.3 s for 4096 environments (0.5 s
  with torch in single precision, on a laptop CPU); that is done every `aerodynamics_dt`, every tenth
  step to begin with. With `aerodynamics_implicit=False` it is 1.4 ms, 0.15 s and 0.07 s.
- The buoyancy is the water's pressure, rho g times the depth, summed over the triangles of the
  shape's skin, each cut where the water's surface crosses it. For a box (12 triangles) and a mesh
  (its own) that is exact on level water at any attitude: the volume under, the middle of it, and
  so the lever that rights a heeled body (a box 2 x 1 x 0.5 m heeled by 0.3 rad: the wall-sided
  formula to 1e-8 N m). A sphere is 320 triangles and a cylinder 32 sides, made as large as holds
  their volume (a spherical cap: within 1 %; a lying cylinder: 0.3 %). On waves the same sum pushes
  a body down the water's slope. A mesh has to be closed. It costs 0.15 ms a step for a box and
  0.3 ms for a sphere, and for 4096 environments 0.02 s and 0.5 s (numpy): many spheres in many
  environments are better given as boxes or coarse meshes. That box rolls with a period of 1.56 s
  (1.46 s by its metacentric height and the water it takes along, without damping).
- The water's resistance on a moving body (its pressure, the water taken along, the waves) still
  goes by eight parts of the shape.
- Water is 800 times as dense as air: a wing's forces there would stop a light body within a
  millisecond, and held as they are at the start of a step they throw it back out at many times its
  speed. So the forces held are not those of the moment but their mean over the time they are held
  for, with the body giving way to them: how they change with the body's motion is found (by working
  them out six more times, the motion a little different), and the motion of the body under them and
  all else that acts on it worked out over that time. A body in balance gets just the forces of the
  moment. A glider thrown into water at 15 m/s at steps of 2 ms slows as steps of 0.01 ms say it
  does, within 3 % (`aerodynamics_dt=0.002`); with the forces every 20 ms it stays stable, but the
  moment of going in is then too coarse to be right (2 m/s for 6 m/s 0.2 s later).
- `MujocoFluids` works out where the bodies are and how they move from `qpos` and `qvel` before the
  forces (what `mj_step` leaves in the data is a step old). `fresh=False` takes the data as it is.
- A capsule or an ellipsoid cannot be a `Float` (it is left out, with a note).
- A wing in elements without induced velocities (`NONE`) is the wing in one piece, cut along its
  span: the same plate, with the drag that comes of the wing's lift in its coefficients, the lift
  spread over the elements as the lifting line spreads it, and of a difference along the span the
  share the downwash leaves. It is for what one piece cannot have: a chord that narrows, twist, the
  unsteady effects. Of the twist, too, each element feels what the lifting line leaves of it: the
  same twist all along as it is, of washout less at the tips and some in the middle. With twist or
  a chord narrowing to half, such a wing lifts as on the lifting line, but for the 3 % by which the
  plate's slope of the finite wing is under the lifting line's.
- A wing in one piece and a wing in elements with `PRANDTL` are two models. In one piece it is Khan and Nahon's
  thin plate: the lift slope of the finite wing from a formula of the aspect ratio, and the force
  square to the plate, so the drag below the stall is about CL tan(alpha). In elements with `PRANDTL`
  the sections are aerofoils (drag 0.01 alpha^2 over the friction) on a lifting line, which gives
  the downwash and the induced drag. Below the stall the two lift the same within a few per cent,
  but the plate drags more (CD 0.12 against 0.05 at 10 degrees, aspect ratio 6). Past the stall
  both are the same flat plate (CD 1.2 broadside). Six elements are enough.
- A wing in one piece that turns has at each place along its span the flow it meets there (six
  places): rolling it is held as the lifting line holds a wing (1.12 N m against 1.13 for 24
  elements, 0.3 m x 1.6 m at 12 m/s and 0.5 rad/s), spinning in still air by the drag of each
  place. Turning about its normal, the half that goes faster lifts more and the wing rolls, again
  as on the lifting line (within 2 %): the lift is spread along the span as the lifting line
  spreads it, less towards the tips, and of a difference between the halves only the share is
  felt that their downwash leaves.
- A wing that turns about its span (pitching), in one piece or in elements, is held as thin
  aerofoil theory says while the flow is on: its lift is that of the flow at three quarters of the
  chord, and the air it turns pushes with rho pi (c/2)^2 U times the rate there (about the quarter
  of the chord the pi/8 rho U c^3 rate of the books). With the flow off, each place along the chord
  is pushed by the flow across it: a plate spinning in still air is held with rho cd rate^2 c^4 / 64
  a metre of span about its middle.
- The lift of a wing in elements is at the quarter of the chord (the site) while the flow is on;
  that of a wing in one piece, Khan and Nahon's plate, 0.075 of the chord behind that. Both have
  the section's own moment besides, which is there with no lift as well: of the camber, pi/2 times
  `zero_lift_aoa` (in radians; -0.057 for -2.08 degrees, where a NACA 2412 has -0.053), and of the
  flap as thin aerofoil theory has it. It takes the nose down: a wing with camber wants a tail
  that pushes down (in the example above the tail is set 12 degrees nose down).
- The lifting line is for wings of an aspect ratio of 3 or more. The sections stall at their own
  angle in the downwash, so a wing in elements stalls a few degrees later than one in one piece.
- The added mass (`enable_unsteady_effects`, wings in elements) is a thin plate's: the fluid of a
  cylinder about the chord, held against a change of the flow along the plate's normal, at the
  middle of the chord. In water that is far more than a fin weighs (16 kg for 0.2 m x 0.5 m), so
  it is not a force from the last step's change of speed but mass and inertia of the body the
  surface is on, where the surface is, in the working out of the forces above; what is applied is
  the force with which that water holds back. (With `aerodynamics_implicit=False` it is a force
  eased by the body's mass, which a surface far from the centre of mass can set spinning.)
- Nothing holds the forces back: no limit of speed, no smoothing. A body thrown tumbling at
  25 m/s in a wind stays stable at a physics step of 2 ms, and so do twelve thrown into water.
- `MOMENTUM` (rotors) has not been checked against anything but the C++ it was ported from. For a
  propeller or a rotor, `Propeller` is the one to use.
- A propeller standing still draws the air through as the rotor formula of the books says (the
  thrust within 3 %), is no better than momentum allows (a figure of merit of 0.69 for a 10 x 4.7
  with flat sections; going ahead, below Froude's efficiency), and pushes nothing when it goes as
  fast as its pitch. It has not been compared with a measured propeller: a real one has arched
  sections and a blade that is not of one width, which `zero_lift_aoa` and `stations` are for.
  Going down through its own wake (the vortex ring) there is no theory: the measured curve of
  Glauert is used, and the shaking of the thrust there is not in it. Not in it either: the speed of
  sound at the tips, cavitation, air drawn down to a propeller near the surface, blades that flap,
  the time the wake takes to follow, and what the wake does to a wing or a hull behind it.
  Four propellers cost 0.16 ms a step, 9 ms for 4096 environments (numpy).
- Under trains of waves the pressure is that of the waves' own flow, exactly: where it falls the
  water is quickened so (to 1e-9). A body as dense as water goes round with the water about it
  (the circle within 1 %), and a slab afloat rides a wave of 0.4 m as the surface does (within
  2 %) and is carried on at 0.016 to 0.019 m/s, as the water is (Stokes: 0.016 m/s). The waves are
  those of deep water (no bottom), small against their length; they are not changed by the bodies
  in them, and the waves a body makes are not seen by another. The surface itself is taken to
  first order: the pressure there is off by the square of the steepness (5 mm of water for that
  wave). A sea of 24 trains adds 0.1 ms a step for a float, and 50 ms for 4096 environments
  (numpy); `Settings(wave_motion=False)` leaves it out.

## Examples

```bash
python3 examples/glider.py                                   # prints where the glider is
python3 examples/floating.py
python3 examples/propellers.py                               # a boat driven across a sea, a quadrotor that hovers and climbs
python3 examples/waves.py                                    # floats and a body under water in a wave
MUJOCO_GL=egl python3 examples/glider.py --gif docs/aero.gif # the pictures above (needs Pillow)
MUJOCO_GL=egl python3 examples/floating.py --gif docs/hydro.gif
MUJOCO_GL=egl python3 examples/propellers.py --gif docs/propeller.gif
MUJOCO_GL=egl python3 examples/waves.py --gif docs/waves.gif
```

## Tests

`python3 -m pytest -q`; see [tests/README.md](tests/README.md) for what is compared with what.

## License

Apache-2.0, Copyright 2026 Masaaki Hijikata (hijimasa). The models are ports of earlier works; they and
their licences are in [NOTICE](NOTICE).
