"""A boat driven by a propeller across a sea, and a quadrotor that hovers and then climbs.

    python3 examples/propellers.py
    MUJOCO_GL=egl python3 examples/propellers.py --gif docs/propeller.gif   # both in one picture
"""
import argparse
import math
import os
import sys

import mujoco
import numpy as np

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


FILM = '''<mujoco>
  <option timestep="0.002"/>
  <visual><global offwidth="480" offheight="270"/><headlight ambient="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="1 1 1" width="64" height="64"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.8 0.8 0.75" rgb2="0.7 0.7 0.65" width="64" height="64"/>
    <material name="floor" texture="floor" texrepeat="16 4"/>
  </asset>
  <worldbody>
    <light directional="true" dir="0.2 0.4 -1"/>
    <geom type="plane" pos="2.5 0 -1.2" size="8 2 1" material="floor"/>
    <body name="boat" pos="0 0 0.02"><freejoint/>
      <geom name="hull" type="box" size="0.6 0.2 0.12" density="350" rgba="0.95 0.8 0.3 1"/>
      <geom type="box" pos="0 0 -0.14" size="0.3 0.02 0.04" density="6000" rgba="0.4 0.4 0.45 1"/>
      <geom type="cylinder" pos="-0.65 0 -0.1" euler="0 90 0" size="0.06 0.01" mass="0" rgba="0.2 0.2 0.25 1"/>
      <site name="screw" pos="-0.65 0 -0.1" euler="0 90 0"/>
    </body>
    <body name="quad" pos="1.6 0 0.7"><freejoint/>
      <geom type="box" size="0.2 0.2 0.03" mass="0.8" rgba="0.8 0.1 0.15 1"/>
      %s
    </body>
  </worldbody>
</mujoco>''' % "".join(f'<site name="p{i}" pos="{x} {y} 0.03"/><geom type="cylinder" pos="{x} {y} 0.03" size="0.127 0.006" mass="0" rgba="0.15 0.15 0.2 0.8"/>'
                     for i, (x, y) in enumerate(((0.2, 0.2), (-0.2, 0.2), (-0.2, -0.2), (0.2, -0.2))))


def film(path, seconds=10.0):
    """The boat on its sea and the quadrotor over it, in one picture."""
    from PIL import Image

    model = mujoco.MjModel.from_xml_string(FILM)
    data = mujoco.MjData(model)
    rotor = dict(diameter=0.254, pitch=0.119, blades=2, chord=0.02)
    water = Water(0.0, sea(significant_height=0.15, peak_period=2.5, direction=180.0, spread=0.0))  # a sea from ahead
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.35, hydrodynamic=True)], water=water,
                          propellers=[Propeller(site="screw", diameter=0.12, pitch=0.1, blades=3, chord=0.035, fluid_medium=WATER)]
                          + [Propeller(site=f"p{i}", turns=1 if i % 2 == 0 else -1, **rotor) for i in range(4)])
    assert not fluids.notes, fluids.notes
    hover = 2 * math.pi * math.sqrt(0.8 * 9.81 / 4 / (coefficients(Propeller(**rotor), 0.0)[0] * 1.225 * 0.254 ** 4))
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 270, 480)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (2.3, 0.0, 0.75)
    camera.distance, camera.azimuth, camera.elevation = 5.0, 90.0, -6.0
    frames = []
    for step in range(int(round(seconds / model.opt.timestep))):
        # The screw at 900 turns a minute; the rotors hold the quadrotor up, turn 3 % faster for two seconds - it climbs -
        # and then as before: the air it climbs through takes the thrust back, and it comes to rest higher up.
        fluids.set_propeller_speed([2 * math.pi * 15.0] + [hover * (1.03 if 2.0 < data.time <= 4.0 else 1.0)] * 4)
        fluids.apply(data)
        mujoco.mj_step(model, data)
        if step % 25 == 0:  # 20 pictures a second
            renderer.update_scene(data, camera)
            scene, columns = renderer.scene, 160
            x = -4.0 + (np.arange(columns) + 0.5) * (13.0 / columns)
            level, _ = water.at(np.stack([x, 0.0 * x + 0.6, 0.0 * x], -1), data.time)
            for i in range(columns):  # a picture of the water (it touches nothing): a wall behind the boat, up to the surface
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([6.5 / columns, 0.01, 0.5 * (level[i] + 1.2)]),
                                    np.array([x[i], 0.6, 0.5 * (level[i] - 1.2)]), np.eye(3).flatten(), np.array([0.35, 0.6, 0.9, 1.0], dtype=np.float32))
                scene.ngeom += 1
            frames.append(renderer.render().copy())
    print(f"boat at x {data.body('boat').xpos[0]:.2f} m, quadrotor at z {data.body('quad').xpos[2]:.2f} m after {seconds:.0f} s")
    pictures = [Image.fromarray(f).quantize(96, dither=Image.NONE) for f in frames]
    pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=50, loop=0, optimize=True)
    print(f"{path}: {len(frames)} pictures, {os.path.getsize(path) / 1e6:.1f} MB")
    renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gif", help="write the boat and the quadrotor, in one scene, to this file")
    args = parser.parse_args()
    if args.gif:
        film(args.gif)
    else:
        boat()
        quad()
