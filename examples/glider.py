"""A glider beside the same body without wings: thrown level at 12 m/s, one glides and the
other falls.

    python3 examples/glider.py                 # prints where the two are
    MUJOCO_GL=egl python3 examples/glider.py --gif docs/aero.gif
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mjaerohydro import AIR, Surface  # noqa: E402
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402

BODY = '''
    <body name="{name}" pos="0 {y} 30">
      <freejoint/>
      <geom type="capsule" fromto="-0.55 0 0 0.6 0 0" size="0.035" mass="1.2" rgba="{rgba}"/>
      <geom type="box" pos="0 0 0.03" size="0.15 0.8 0.008" mass="0.6" rgba="{rgba}"/>
      <geom type="box" pos="-0.5 0 0.03" size="0.075 0.25 0.006" euler="0 5 0" mass="0.1" rgba="{rgba}"/>
      <geom type="box" pos="-0.5 0 0.11" size="0.075 0.006 0.09" mass="0.1" rgba="{rgba}"/>
      <site name="{name}_wing" pos="0 0 0.03"/>
      <site name="{name}_tail" pos="-0.5 0 0.03" euler="0 5 0"/>   <!-- 5 degrees nose down: it holds the nose up -->
      <site name="{name}_fin" pos="-0.5 0 0.11" euler="90 0 0"/>
    </body>'''
MODEL = '''<mujoco>
  <option timestep="0.002"/>
  <visual><global offwidth="480" offheight="270"/><headlight ambient="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.75 0.95" rgb2="0.9 0.95 1" width="64" height="64"/>
    <texture name="ground" type="2d" builtin="checker" rgb1="0.42 0.56 0.36" rgb2="0.45 0.6 0.38" width="64" height="64"/>
    <material name="ground" texture="ground" texrepeat="40 40"/>
  </asset>
  <worldbody>
    <light directional="true" dir="0.3 0.3 -1"/>
    <geom type="plane" size="1000 1000 1" material="ground"/>''' + BODY.format(name="glider", y=0, rgba="0.95 0.95 0.95 1") + \
    BODY.format(name="stone", y=2.5, rgba="0.9 0.35 0.25 1") + '''
  </worldbody>
</mujoco>'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gif", help="write the flight to this file")
    parser.add_argument("--seconds", type=float, default=7.0)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    fluids = MujocoFluids(model, surfaces=[
        Surface(site="glider_wing", chord=0.3, span=1.6, zero_lift_aoa=-3.0, fluid_medium=AIR, num_elements=6),
        Surface(site="glider_tail", chord=0.15, span=0.5, fluid_medium=AIR),
        Surface(site="glider_fin", chord=0.15, span=0.18, fluid_medium=AIR)])
    assert not fluids.notes, fluids.notes
    data.qvel[0] = data.qvel[6] = 12.0  # both thrown level
    mujoco.mj_forward(model, data)

    frames, renderer, camera = [], None, None
    if args.gif:
        renderer = mujoco.Renderer(model, 270, 480)
        camera = mujoco.MjvCamera()
        camera.type, camera.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, model.body("glider").id
        camera.distance, camera.azimuth, camera.elevation = 5.5, 120.0, -10.0
    every = int(round(0.05 / model.opt.timestep))  # 20 pictures a second
    for step in range(int(round(args.seconds / model.opt.timestep))):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        if step % 500 == 499:
            g, s = data.body("glider").xpos, data.body("stone").xpos
            print(f"t {data.time:4.1f} s   glider x {g[0]:6.1f} m  z {g[2]:5.1f} m  {np.linalg.norm(data.qvel[:3]):5.1f} m/s"
                  f"   without wings x {s[0]:6.1f} m  z {s[2]:5.1f} m")
        if renderer is not None and step % every == 0:
            renderer.update_scene(data, camera)
            frames.append(renderer.render().copy())
    if frames:
        from PIL import Image

        pictures = [Image.fromarray(f).quantize(64, dither=Image.NONE) for f in frames]
        pictures[0].save(args.gif, save_all=True, append_images=pictures[1:], duration=50, loop=0, optimize=True)
        print(f"{args.gif}: {len(frames)} pictures, {os.path.getsize(args.gif) / 1e6:.1f} MB")
        renderer.close()


if __name__ == "__main__":
    main()
