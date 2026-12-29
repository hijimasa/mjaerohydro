# mjaerohydro

Aerodynamic surfaces, buoyancy and the water's resistance for robots in [MuJoCo](https://mujoco.org),
for many environments at once.

- **Wings and fins**: lift, drag and stall after Khan and Nahon (2015), in one piece or in blade
  elements along the span, with induced velocity (Prandtl, momentum, simple wake) and unsteady
  effects (Wagner lag, added mass). In air, in water, or by where the water's surface is.
- **Floating and sinking**: a geom cut into eight voxels, each pushing up as far as it is under
  water; level water or waves; wind and current.
- **The water's resistance**: friction (ITTC 1957), pressure and suction drag, slamming, and the
  air on what is above the water.
- **Batched**: every array has the environments first. The same code runs on numpy and on torch,
  on a CPU or a GPU.

Surfaces and floating shapes are named by the model's own sites, geoms and bodies; nothing is added
to the MJCF. These are *not* MuJoCo's built-in fluid forces (the ellipsoid model of
`<option density viscosity>`), and they do not need them: the forces are worked out here and written
to `xfrc_applied`.

## Status

| Part | State |
|---|---|
| The models (`aero.py`, `water.py`, `buoyancy.py`) | agree with a C++ implementation of the same to 1e-14 (aerodynamics) and within 1e-9 (water) |
| MuJoCo on the CPU (`mujoco.py`) | a boat and a glider move as in the simulator that C++ runs in, 5e-14 m and 7e-13 m apart |
| mjlab (`mjlab.py`) | **experimental: never run against mjlab.** Written from mjlab 1.6.0's source; tried only on a stand-in (below) |
| GPU | not run. torch on the CPU is |

## Install

```bash
git clone https://github.com/hijimasa/mjaerohydro && cd mjaerohydro
pip install -e .                     # numpy only
pip install -e ".[torch,mujoco,test]"
```

Python 3.10 or later.

## Use

```xml
<body name="glider" pos="0 0 100">
  <freejoint/>
  <geom name="hull" type="box" size="0.4 0.1 0.05" mass="2"/>
  <site name="wing" pos="0.05 0 0.03"/>            <!-- x: the chord, ahead; y: the span, to the left; z: the normal -->
  <site name="tail" pos="-0.4 0 0.03"/>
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
    surfaces=[Surface(site="wing", chord=0.3, span=1.6, zero_lift_aoa=-3.0, fluid_medium=AIR, num_elements=6),
              Surface(site="tail", chord=0.15, span=0.5, fluid_medium=AIR),
              Surface(site="fin", chord=0.15, span=0.3, fluid_medium=AIR)],
    floats=[Float(geom="hull", density=0.4, hydrodynamic=True)],
    water=Water(0.0), wind=(3.0, 0.0, 0.0), current=(0.2, 0.0, 0.0))
print(fluids.notes)             # what was left out, and why

mujoco.mj_forward(model, data)
for _ in range(5000):
    fluids.apply(data)          # before every mj_step: adds to xfrc_applied (and takes its last addition out)
    mujoco.mj_step(model, data)
```

This one glides down from 100 m, lands on the water and floats.

### `Surface`: a wing or a fin

Attached to a `site`, a `geom` or a `body` (one of them), whose frame is the surface's: x ahead along
the chord, y to the left along the span, z up along the normal. `origin_xyz` and `origin_quat` shift and
turn it from there.

| | Default | |
|---|---|---|
| `chord`, `span` | 1, 1 | [m]. The aspect ratio is span / chord unless `auto_aspect_ratio=False` and `aspect_ratio` |
| `lift_slope` | 6.28 | of the section [1/rad]; corrected for the aspect ratio |
| `zero_lift_aoa` | 0 | [deg] |
| `stall_angle_high_air`, `_low_air`, `_high_water`, `_low_water` | 15, -15, 12, -12 | [deg] |
| `skin_friction_air`, `_water` | 0.02, 0.01 | |
| `fluid_medium` | `AUTO` | `AIR`, `WATER`, or `AUTO`: by how far the surface is under the water's surface |
| `air_density`, `water_density` | 1.225, 1027 | [kg/m3] |
| `flap_fraction`, `max_flap_angle` | 0, 50 | the flap's share of the chord; moved with `fluids.fluids.set_flap_angle(radians)` |
| `num_elements` | 1 | above 1: blade elements along the span, each meeting the flow of its own place |
| `induced_velocity_model` | `PRANDTL` | `NONE`, `PRANDTL` (wings), `MOMENTUM` (rotors), `SIMPLE_WAKE` (flapping) |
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

The body is the one the geom is on, with the bodies fixed to it. In the water it is also slowed (by
1 a second all under). `hydrodynamic=True` adds the water's resistance, with `hydro=Hydro(...)` for its
coefficients (`c_pd1`, `c_pd2`, `f_p` for pressure drag, `c_sd1`, `c_sd2`, `f_s` for suction,
`slamming_power`, `max_acceleration`, `slamming_multiplier`, `air_resistance_coefficient`, and
`enable_viscous_resistance` / `_pressure_drag` / `_slamming_force` / `_air_resistance`).

### `Water`, wind and current

`Water(level, Waves(...), Extent(...))`. The waves are a mesh of 100 m squares about the origin whose
corners rise and fall (`Waves(height=0.2, speed=1.0, noise_strength=0.1)`); `Waves(enabled=False)` is
level water. By default the water is a box 1000 m wide and 8 m deep that something has to reach into
to be in the water; `Extent(bounded=False)` is water without sides or bottom.

`wind` and `current` are the air's and the water's own velocity [m/s], the same everywhere.
`fluids.fluids.wind`, `.current` and `.water` may be set at any time.

### `Settings`

| | Default | |
|---|---|---|
| `aerodynamics_dt`, `hydrodynamics_dt` | 0.02 | [s] how often the aerodynamics and the water's resistance are worked out; held between. The buoyancy is worked out every step |
| `water_density` | 1.0 | of the buoyancy, against fresh water's |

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
place of what other terms wrote for the same bodies.

## Good to know

- One environment costs about as much as a thousand: with numpy, 0.2 to 0.6 ms a step for one robot,
  0.37 s for 4096 environments of four surfaces (0.12 s with torch in single precision, on a laptop CPU).
- The water's resistance takes a root of the cosine between a voxel's motion and the water's normal:
  where a voxel turns from rising to sinking it is sensitive to the last digits. That is the model.
- A surface on `AUTO` that hits the water fast meets 800 times the density from one step to the next;
  expect the simulation to need small steps there.
- A capsule or an ellipsoid cannot be a `Float` (it is left out, with a note).

## Tests

`python3 -m pytest -q`; see [tests/README.md](tests/README.md) for what is compared with what.

## License

Apache-2.0, Copyright 2026 Masaaki Hijikata (hijimasa). The models are ports of earlier works; they and
their licences are in [NOTICE](NOTICE).
