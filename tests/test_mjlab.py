"""MjlabFluids on a stand-in for mjlab's Simulation: several MuJoCo simulations (on the CPU)
whose state is handed over as torch tensors with the environments first, as mjlab's is.
The forces must be those the CPU side works out for each simulation by itself. mjlab itself
is not part of this (it cannot run where this was written)."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from mjaerohydro.mjlab import MjlabFluids  # noqa: E402
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402
from mjaerohydro.water import WaterSurface  # noqa: E402
from robots import ROBOTS  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "reference")
WIND, CURRENT = (5.0, 2.0, 0.0), (0.3, -0.1, 0.0)


class FakeSim:
    """What MjlabFluids reads of mjlab's Simulation."""

    def __init__(self, model, datas):
        self.mj_model, self.datas, self.num_envs, self.device = model, datas, len(datas), "cpu"
        self.data = SimpleNamespace(xfrc_applied=torch.zeros((len(datas), model.nbody, 6), dtype=torch.float64))
        self.refresh()

    def refresh(self):
        for name in ("xpos", "xquat", "xipos", "subtree_com", "cvel"):
            setattr(self.data, name, torch.as_tensor(np.stack([getattr(d, name) for d in self.datas])))
        self.data.time = torch.as_tensor([d.time for d in self.datas])


@pytest.mark.parametrize("name, start", [("boat", 50.3), ("glider", 200.0)])
def test_every_environment_gets_the_forces_of_the_cpu_side(name, start):
    model = mujoco.MjModel.from_xml_path(os.path.join(HERE, name + ".xml"))
    datas, alone = [], []
    for k in range(3):  # three environments, each started somewhere else
        data = mujoco.MjData(model)
        data.qpos[:3] += [10.0 * k, -7.0 * k, 0.1 * k]
        data.qvel[:6] = [0.5 * k, 0.0, 0.0, 0.0, 0.2 * k, 0.1 * k]
        mujoco.mj_forward(model, data)
        datas.append(data)
        alone.append(MujocoFluids(model, prefix=name + "/", **ROBOTS[name], water=WaterSurface(50.0), wind=WIND, current=CURRENT,
                                  fresh=False))  # (the stand-in's data is a step old, and taken as it is)
    sim = FakeSim(model, datas)
    together = MjlabFluids(sim, prefix=name + "/", **ROBOTS[name], water=WaterSurface(50.0), wind=WIND, current=CURRENT, dtype=torch.float64)
    largest = worst = 0.0
    for step in range(600):
        if step == 300:  # environment 1 is reset: back to the start, and what the forces remember with it
            mujoco.mj_resetData(model, datas[1])
            mujoco.mj_forward(model, datas[1])
            alone[1].reset()
            together.reset(torch.tensor([1]))
            together.fluids.steps = alone[0].fluids.steps  # (the count of the steps is one for all)
            alone[1].fluids.steps = alone[0].fluids.steps
        sim.refresh()
        together.apply()
        for k, data in enumerate(datas):
            alone[k].apply(data)
            want, got = data.xfrc_applied, sim.data.xfrc_applied[k].numpy()
            largest = max(largest, np.abs(want).max())
            # (Not to the last digit: the attitudes come by way of quaternions here, and where
            # a voxel turns from rising to sinking the water's resistance goes with the root
            # of next to nothing, which makes much of a last digit.)
            worst = max(worst, np.abs(got - want).max() / max(1.0, np.abs(want).max()))
            assert worst <= 1e-5, f"step {step}, environment {k}"
            mujoco.mj_step(model, data)
    assert largest > 5.0  # there were forces to speak of
    print(f"{name}: worst difference {worst:.1e} of the force")
