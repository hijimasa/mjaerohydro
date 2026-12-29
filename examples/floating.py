"""Shapes of different densities dropped into a tank: the light ones float (the lighter, the
higher), the heavy one sinks; a current carries the floating ones along.

    python3 examples/floating.py               # prints where they are
    MUJOCO_GL=egl python3 examples/floating.py --gif docs/hydro.gif
"""
import argparse
import os
import sys

import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mjaerohydro import Float, Water, Waves  # noqa: E402
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402

# name, the geom, its density against water's, colour
SHAPES = [("box_03", 'type="box" size="0.2 0.15 0.1"', 0.3, "0.95 0.8 0.3 1"),
          ("ball_06", 'type="sphere" size="0.15"', 0.6, "0.9 0.45 0.2 1"),
          ("drum_09", 'type="cylinder" size="0.12 0.12"', 0.9, "0.3 0.7 0.4 1"),
          ("brick_20", 'type="box" size="0.12 0.12 0.12"', 2.0, "0.5 0.5 0.55 1")]
BODIES = "".join(f'''
    <body name="{name}" pos="{-1.2 + 0.8 * i} 0 0.45" euler="{4 * i} {4 + 3 * i} 0">
      <freejoint/><geom name="{name}" {geom} density="{1000 * density}" rgba="{rgba}"/>
    </body>''' for i, (name, geom, density, rgba) in enumerate(SHAPES))
MODEL = f'''<mujoco>
  <option timestep="0.002"/>
  <visual><global offwidth="480" offheight="270"/><headlight ambient="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="1 1 1" width="64" height="64"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.8 0.8 0.75" rgb2="0.7 0.7 0.65" width="64" height="64"/>
    <material name="floor" texture="floor" texrepeat="12 6"/>
  </asset>
  <worldbody>
    <light directional="true" dir="0.2 0.4 -1"/>
    <geom type="plane" pos="0 0 -1.2" size="3 1.5 1" material="floor"/>
    <!-- Only a picture of the water (level at z = 0): it touches nothing. -->
    <geom type="box" pos="0 0 -0.6" size="3 1.5 0.6" rgba="0.2 0.5 0.9 0.25" contype="0" conaffinity="0"/>{BODIES}
  </worldbody>
</mujoco>'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gif", help="write the scene to this file")
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    fluids = MujocoFluids(model, floats=[Float(geom=name, density=density, hydrodynamic=True) for name, _, density, _ in SHAPES],
                          water=Water(0.0, Waves(enabled=False)), current=(0.15, 0.0, 0.0))  # level water
    assert not fluids.notes, fluids.notes
    mujoco.mj_forward(model, data)

    frames, renderer, camera = [], None, None
    if args.gif:
        renderer = mujoco.Renderer(model, 270, 480)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.2, 0.0, -0.35)
        camera.distance, camera.azimuth, camera.elevation = 4.2, 90.0, -12.0
    every = int(round(0.05 / model.opt.timestep))  # 20 pictures a second
    for step in range(int(round(args.seconds / model.opt.timestep))):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        if step % 1000 == 999:
            print(f"t {data.time:4.1f} s  " + "  ".join(f"{name} x {data.body(name).xpos[0]:5.2f} z {data.body(name).xpos[2]:5.2f}"
                                                        for name, *_ in SHAPES))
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
