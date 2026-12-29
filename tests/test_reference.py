"""The same robots in the reference simulator (C++, see tests/README.md) and here: a boat on the waves in
wind and current (buoyancy, the water's resistance, a sail on a body fixed to the hull), and
a glider (a wing in blade elements with unsteady effects, a tail, a fin that turns freely).
tests/reference/trajectories.json is where the reference simulator had them.

The two are the same model stepped by the same MuJoCo, so they stay together to the last
digits; a flight is chaotic, though, and another version of MuJoCo may part them sooner.
"""
import json
import os

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from mjaerohydro.mujoco import MujocoFluids  # noqa: E402
from robots import ROBOTS  # noqa: E402
from mjaerohydro.water import WaterSurface  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "reference")
NODE = json.load(open(os.path.join(HERE, "trajectories.json")))


@pytest.mark.parametrize("name", ["boat", "glider"])
def test_the_robot_moves_as_in_the_reference_simulator(name):
    model = mujoco.MjModel.from_xml_path(os.path.join(HERE, name + ".xml"))
    data = mujoco.MjData(model)
    fluids = MujocoFluids(model, prefix=name + "/", **ROBOTS[name], water=WaterSurface(NODE["water_level"]), wind=NODE["wind"],
                          current=NODE["current"])
    assert not fluids.notes
    mujoco.mj_forward(model, data)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name + "/base_link")
    steps, apart, turned, travelled = 0, 0.0, 0.0, 0.0
    start = data.xpos[body].copy()
    for row in NODE[name]:
        while steps < int(round(row[0] / model.opt.timestep)):
            fluids.apply(data)
            mujoco.mj_step(model, data)
            steps += 1
        # The reference simulator reports the body where the step's kinematics had it (xpos, not qpos).
        apart = max(apart, np.linalg.norm(data.xpos[body] - row[1:4]))
        turned = max(turned, min(np.linalg.norm(data.xquat[body] - row[4:8]), np.linalg.norm(data.xquat[body] + row[4:8])))
        travelled = np.linalg.norm(data.xpos[body] - start)
    assert travelled > 2.0  # it did go somewhere
    assert apart < 1e-6 and turned < 1e-6, f"{apart:.2e} m, {turned:.2e} apart from the reference"
