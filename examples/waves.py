"""Bodies in a wave: two that float ride it, and one as dense as water goes round under it as
the water itself does (its path is drawn).

    python3 examples/waves.py               # prints where they are
    MUJOCO_GL=egl python3 examples/waves.py --gif docs/waves.gif
"""
import argparse
import math
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mjaerohydro import Extent, Float, Water, Wave  # noqa: E402
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402

HEIGHT, PERIOD = 0.4, 2.5  # [m] from trough to crest, [s]: 9.8 m long
# name, the geom, its density against water's, where it starts (x, z), colour
SHAPES = [("raft", 'type="box" size="0.35 0.3 0.05"', 0.5, (-1.6, 0.2), "0.95 0.8 0.3 1"),
          ("buoy", 'type="cylinder" size="0.22 0.1"', 0.6, (1.4, 0.0), "0.95 0.5 0.15 1"),
          ("drifter", 'type="box" size="0.1 0.1 0.1"', 1.0, (0.0, -0.7), "0.85 0.1 0.2 1")]
BODIES = "".join(f'''
    <body name="{name}" pos="{x} 0 {z}"><freejoint/><geom name="{name}" {geom} density="{1000 * density}" rgba="{rgba}"/></body>'''
                 for name, geom, density, (x, z), rgba in SHAPES)
MODEL = f'''<mujoco>
  <option timestep="0.002"/>
  <visual><global offwidth="480" offheight="270"/><headlight ambient="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="1 1 1" width="64" height="64"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.8 0.8 0.75" rgb2="0.7 0.7 0.65" width="64" height="64"/>
    <material name="floor" texture="floor" texrepeat="16 4"/>
  </asset>
  <worldbody>
    <light directional="true" dir="0.2 0.4 -1"/>
    <geom type="plane" pos="0 0 -2" size="8 2 1" material="floor"/>{BODIES}
  </worldbody>
</mujoco>'''


def draw_water(scene, water, time, half_width=6.0, behind=0.6, bottom=-2.0, columns=160):
    """A picture of the water in the scene (it touches nothing): a wall behind the bodies,
    up to the water's surface."""
    wide = 2.0 * half_width / columns
    x = -half_width + (np.arange(columns) + 0.5) * wide
    level, _ = water.at(np.stack([x, 0.0 * x, 0.0 * x], -1), time)
    for i in range(columns):
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([0.5 * wide, 0.01, 0.5 * (level[i] - bottom)]),
                            np.array([x[i], behind, 0.5 * (level[i] + bottom)]), np.eye(3).flatten(), np.array([0.35, 0.6, 0.9, 1.0], dtype=np.float32))
        scene.ngeom += 1


def draw_path(scene, path):
    for point in path:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.015, 0.0, 0.0]), np.array(point), np.eye(3).flatten(),
                            np.array([0.6, 0.05, 0.1, 1.0], dtype=np.float32))
        scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gif", help="write the scene to this file")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(MODEL)
    data = mujoco.MjData(model)
    water = Water(0.0, Wave(height=HEIGHT, period=PERIOD), Extent(bounded=False))
    fluids = MujocoFluids(model, floats=[Float(geom=name, density=density) for name, _, density, _, _ in SHAPES], water=water)
    assert not fluids.notes, fluids.notes
    # The one under water starts as the water about it moves: it is a piece of the water.
    drifter = model.body("drifter")
    start = data.qpos[model.jnt_qposadr[drifter.jntadr[0]]:][:3].copy()
    dof = model.jnt_dofadr[drifter.jntadr[0]]
    data.qvel[dof:dof + 3] = water.motion(start[None], 0.0)[0][0]
    mujoco.mj_forward(model, data)
    k = (2 * math.pi / PERIOD) ** 2 / 9.81
    print(f"the wave: {2 * math.pi / k:.1f} m long; the water at the drifter's depth goes round a circle of {0.5 * HEIGHT * math.exp(k * start[2]):.3f} m")

    frames, renderer, camera, path = [], None, None, []
    if args.gif:
        renderer = mujoco.Renderer(model, 270, 480)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.0, 0.0, -0.35)
        camera.distance, camera.azimuth, camera.elevation = 5.2, 90.0, -6.0
    every = int(round(0.05 / model.opt.timestep))  # 20 pictures a second
    low, high = [1e9] * 3, [-1e9] * 3
    for step in range(int(round(args.seconds / model.opt.timestep))):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        at = data.body("drifter").xpos
        low, high = [min(a, b) for a, b in zip(low, at)], [max(a, b) for a, b in zip(high, at)]
        if step % 1250 == 1249:
            print(f"t {data.time:4.1f} s  " + "  ".join(f"{name} x {data.body(name).xpos[0]:5.2f} z {data.body(name).xpos[2]:5.2f}" for name, *_ in SHAPES))
        if renderer is not None and step % every == 0:
            path.append(at.copy())
            renderer.update_scene(data, camera)
            draw_path(renderer.scene, path)
            draw_water(renderer.scene, water, data.time)
            frames.append(renderer.render().copy())
    w = 2 * math.pi / PERIOD
    print(f"the drifter went {0.5 * (high[2] - low[2]):.3f} m up and down and was carried on {at[0] - start[0]:.2f} m; "
          f"the water there is carried on {(0.5 * HEIGHT) ** 2 * w * k * math.exp(2 * k * start[2]) * data.time:.2f} m (Stokes)")
    if frames:
        from PIL import Image

        pictures = [Image.fromarray(f).quantize(64, dither=Image.NONE) for f in frames]
        pictures[0].save(args.gif, save_all=True, append_images=pictures[1:], duration=50, loop=0, optimize=True)
        print(f"{args.gif}: {len(frames)} pictures, {os.path.getsize(args.gif) / 1e6:.1f} MB")
        renderer.close()


if __name__ == "__main__":
    main()
