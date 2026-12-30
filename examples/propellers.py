"""A boat driven by a propeller across a sea, and a quadrotor that hovers and then climbs.

    python3 examples/propellers.py
"""
import math
import os
import sys

import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mjaerohydro import WATER, Float, Propeller, Water, sea  # noqa: E402
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402
from mjaerohydro.propeller import coefficients  # noqa: E402

BOAT = '''<mujoco><option timestep="0.002"/><worldbody>
  <body name="boat" pos="0 0 0.02"><freejoint/>
    <geom name="hull" type="box" size="0.6 0.2 0.12" density="350"/>
    <geom type="box" pos="0 0 -0.14" size="0.3 0.02 0.04" density="6000"/>  <!-- a keel, to keep it upright -->
    <site name="screw" pos="-0.65 0 -0.1" euler="0 90 0"/>                  <!-- its z, the way it pushes, along the boat's x -->
  </body>
</worldbody></mujoco>'''

QUAD = '''<mujoco><option timestep="0.002"/><worldbody>
  <body name="quad" pos="0 0 2"><freejoint/>
    <geom type="box" size="0.05 0.05 0.02" mass="0.8"/>
    <site name="p0" pos="0.15 0.15 0.03"/><site name="p1" pos="-0.15 0.15 0.03"/>
    <site name="p2" pos="-0.15 -0.15 0.03"/><site name="p3" pos="0.15 -0.15 0.03"/>
  </body>
</worldbody></mujoco>'''


def boat():
    model = mujoco.MjModel.from_xml_string(BOAT)
    data = mujoco.MjData(model)
    screw = Propeller(site="screw", diameter=0.12, pitch=0.1, blades=3, chord=0.035, fluid_medium=WATER)
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.35, hydrodynamic=True)], propellers=[screw],
                          water=Water(0.0, sea(significant_height=0.15, peak_period=2.5, direction=150.0)))  # a sea from ahead, a little from the side
    assert not fluids.notes, fluids.notes
    fluids.set_propeller_speed(2 * math.pi * 15.0)  # 900 turns a minute
    mujoco.mj_forward(model, data)
    for step in range(int(round(20.0 / model.opt.timestep))):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        if step % 2500 == 2499:
            up = data.body("boat").xmat[8]
            print(f"boat  t {data.time:4.1f} s  x {data.qpos[0]:6.2f} m  y {data.qpos[1]:5.2f} m  z {data.qpos[2]:5.2f} m  "
                  f"speed {data.qvel[0]:4.2f} m/s  upright {up:4.2f}")


def quad():
    model = mujoco.MjModel.from_xml_string(QUAD)
    data = mujoco.MjData(model)
    rotor = dict(diameter=0.254, pitch=0.119, blades=2, chord=0.02)  # 10 x 4.7 inches
    fluids = MujocoFluids(model, propellers=[Propeller(site=f"p{i}", turns=1 if i % 2 == 0 else -1, **rotor) for i in range(4)])
    # The speed at which four of them carry 0.8 kg in still air, from the propeller's own thrust coefficient.
    kt = coefficients(Propeller(**rotor), 0.0)[0]
    hover = 2 * math.pi * math.sqrt(0.8 * 9.81 / 4 / (kt * 1.225 * 0.254 ** 4))
    fluids.set_propeller_speed(hover)
    mujoco.mj_forward(model, data)
    print(f"quad  hovers at {hover * 60 / (2 * math.pi):.0f} turns a minute")
    for step in range(int(round(8.0 / model.opt.timestep))):
        if step == 1000:
            fluids.set_propeller_speed(1.1 * hover)  # a tenth faster: it climbs, until the air coming down at it takes the thrust back to its weight
        fluids.apply(data)
        mujoco.mj_step(model, data)
        if step % 500 == 499:
            print(f"quad  t {data.time:3.1f} s  z {data.qpos[2]:5.2f} m  climbing at {data.qvel[2]:5.2f} m/s")


if __name__ == "__main__":
    boat()
    quad()
