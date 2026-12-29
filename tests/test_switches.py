"""What Settings lets be left out of the water's forces on the floats, to save its time: with
each left out, what is left is the rest."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from mjaerohydro import Float, Settings  # noqa: E402
from mjaerohydro.buoyancy import FloatingBodies  # noqa: E402
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402
from mjaerohydro.water import Extent, WaterSurface, Waves  # noqa: E402

LEVEL = WaterSurface(0.0, Waves(enabled=False), Extent(bounded=False))


def slab(seconds, z=0.0, push=None, velocity=None, **world):
    """A slab of 0.6 x 0.6 x 0.1 m, half as dense as water: where it is after the given time."""
    model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.002"/><worldbody><body name="base_link"><freejoint/>
<geom name="hull" type="box" size="0.3 0.3 0.05" density="500" contype="0" conaffinity="0"/></body></worldbody></mujoco>''')
    fluids = MujocoFluids(model, floats=[Float(geom="hull", density=0.5)], water=LEVEL, **world)
    data = mujoco.MjData(model)
    data.qpos[2] = z
    if velocity is not None:
        data.qvel[:3] = velocity
    mujoco.mj_forward(model, data)
    heights = []
    for _ in range(int(round(seconds / model.opt.timestep))):
        fluids.apply(data)
        if push is not None:
            data.qfrc_applied[:3] = push
        mujoco.mj_step(model, data)
        heights.append(data.qpos[2])
    return data, np.array(heights)


def test_all_of_them_are_on_unless_said():
    assert Settings().wave_resistance and Settings().wave_making and Settings().float_air_drag


def test_without_the_wave_resistance_a_pushed_slab_goes_as_fast_as_the_pressure_on_its_bow_lets_it(monkeypatch):
    with_waves, _ = slab(40.0, push=(8.0, 0.0, 0.0))

    def never(*args, **kwargs):
        raise AssertionError("the wave resistance is not to be worked out")

    monkeypatch.setattr(FloatingBodies, "wave_resistance", never)
    without, _ = slab(40.0, push=(8.0, 0.0, 0.0), settings=Settings(wave_resistance=False))
    # Half under, the bow shows the water 0.6 x 0.05 m2 and the air as much: 8 N are met at
    # 1/2 1.05 0.03 (1000 + 1.225) v2.
    balance = math.sqrt(8.0 / (0.5 * 1.05 * 0.03 * 1001.225))
    # (To 2 %: the push at the middle and the water's hold below it tilt the slab a little.)
    assert without.qvel[0] == pytest.approx(balance, rel=0.02)
    assert with_waves.qvel[0] < 0.95 * without.qvel[0]


def test_without_the_waves_it_makes_a_dropped_slab_bobs_for_longer(monkeypatch):
    swing = lambda heights: float(np.ptp(heights[-1000:]))  # over the last 2 s
    _, damped = slab(8.0, z=0.03)

    def never(*args, **kwargs):
        raise AssertionError("the waves it makes are not to be worked out")

    monkeypatch.setattr(FloatingBodies, "wave_making", never)
    _, free = slab(8.0, z=0.03, settings=Settings(wave_making=False))
    assert swing(free) > 3.0 * swing(damped)


def test_without_the_air_on_a_float_the_wind_does_not_move_it():
    blown, _ = slab(10.0, wind=(3.0, 0.0, 0.0))
    still, _ = slab(10.0, wind=(3.0, 0.0, 0.0), settings=Settings(float_air_drag=False))
    assert blown.qvel[0] > 0.05
    assert abs(still.qvel[0]) < 1e-9 and abs(still.qpos[0]) < 1e-9


def test_without_the_air_on_a_float_what_is_under_meets_the_water_as_before():
    # All under and going down, there is no air on it either way.
    deep, _ = slab(2.0, z=-3.0, velocity=(0.3, 0.0, -0.2))
    same, _ = slab(2.0, z=-3.0, velocity=(0.3, 0.0, -0.2), settings=Settings(float_air_drag=False))
    np.testing.assert_allclose(same.qvel, deep.qvel, atol=1e-12)
