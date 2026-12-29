"""The forces of a surface are those at the end of the time they are held for, the body having
given way to them (RobotFluids._implicit): what that is for."""

import math

import mujoco
import numpy as np
import pytest

from mjaerohydro import AIR, AUTO, WATER, Settings, Surface, Water, Waves
from mjaerohydro.mujoco import MujocoFluids

GLIDER = '''<mujoco><option timestep="0.002"/><worldbody>
<body name="glider" pos="0 0 11.5"><freejoint/>
  <geom type="box" size="0.4 0.03 0.03" mass="1.6"/>
  <geom type="box" pos="0.05 0 0.03" size="0.15 0.8 0.005" mass="0.3"/>
  <geom type="box" pos="-0.38 0 0.03" size="0.075 0.25 0.004" mass="0.07"/>
  <geom type="box" pos="-0.38 0 0.12" size="0.075 0.004 0.09" mass="0.03"/>
  <site name="wing" pos="0.125 0 0.03"/><site name="tail" pos="-0.3425 0 0.03" euler="0 5 0"/>
  <site name="fin" pos="-0.3425 0 0.12" euler="90 0 0"/>
</body></worldbody></mujoco>'''


def dive(medium=AUTO, timestep=0.002, aerodynamics_dt=0.002, implicit=True, elements=1, seconds=0.3, level=10.0, start=None, every=0.1,
         unsteady=False):
    """The glider thrown nose down at the water 1.5 m below: its speed and height every 0.1 s,
    or None when the simulation went wrong."""
    model = mujoco.MjModel.from_xml_string(GLIDER)
    model.opt.timestep = timestep
    data = mujoco.MjData(model)
    fluids = MujocoFluids(model, surfaces=[
        Surface(site="wing", chord=0.3, span=1.6, zero_lift_aoa=-3.0, fluid_medium=medium, num_elements=elements,
                enable_unsteady_effects=unsteady),
        Surface(site="tail", chord=0.15, span=0.5, fluid_medium=medium),
        Surface(site="fin", chord=0.15, span=0.18, fluid_medium=medium)],
        water=Water(level, Waves(enabled=False)), settings=Settings(aerodynamics_dt=aerodynamics_dt, aerodynamics_implicit=implicit))
    data.qpos[3:7] = [math.cos(0.45), 0.0, math.sin(0.45), 0.0]  # the nose 52 degrees down
    data.qvel[:6] = [9.0, 1.0, -12.0, 0.5, 0.3, 0.2] if start is None else start
    mujoco.mj_forward(model, data)
    rows, each = [], int(round(every / timestep))
    for step in range(int(round(seconds / timestep))):
        fluids.apply(data)
        mujoco.mj_step(model, data)
        if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or not np.isfinite(data.qpos).all():
            return None
        if (step + 1) % each == 0:
            rows.append([np.linalg.norm(data.qvel[:3]), data.qpos[2]])
    return np.array(rows)


@pytest.mark.parametrize("elements", [1, 6])
def test_a_dive_into_water_is_the_one_small_steps_give(elements):
    # Water is 800 times as dense as air: the wing's forces would stop the glider within a
    # millisecond, and held as they are at the start of a step of 2 ms they throw it back out
    # of the water (or the simulation goes wrong altogether).
    thrown = dive(implicit=False, elements=elements, seconds=0.6)
    assert thrown is None or thrown[:, 0].max() > 50.0
    # As they are in the mean over the step, they slow it as steps a tenth as long say they do.
    coarse, fine = dive(elements=elements), dive(timestep=2e-4, aerodynamics_dt=2e-4, elements=elements)
    assert fine[0, 0] > 12.0 and fine[-1, 0] < 4.0 and fine[-1, 1] < 10.3  # in the water, and slowed
    np.testing.assert_allclose(coarse[:, 0], fine[:, 0], rtol=0.03)
    np.testing.assert_allclose(coarse[:, 1], fine[:, 1], atol=0.02)


def test_forces_held_for_ten_steps_do_not_throw_the_glider_out_of_the_water():
    # (What Settings has to begin with: the forces every 20 ms, the physics every 2 ms.)
    for k, start in enumerate([[14.0, 1.0, -5.0, 0.5, 0.3, 0.2], [-3.0, 12.0, -15.0, 6.0, -5.0, 4.0], [18.0, -6.0, -9.0, -2.0, 7.0, -8.0]]):
        rows = dive(aerodynamics_dt=0.02, elements=6 if k else 1, seconds=3.0, start=start)
        assert rows is not None
        assert rows[:, 0].max() < 25.0 and rows[-1, 0] < 4.0 and rows[-1, 1] < 10.5  # (it sinks: there is no Float)


def test_the_water_a_wing_takes_along_does_not_set_it_spinning():
    # The wing takes 116 kg of water along, the glider has 2 kg: as a force from the last
    # step's change of speed that sets it spinning faster and faster; as mass of the body it
    # does not.
    for start in ([9.0, 1.0, -12.0, 0.5, 0.3, 0.2], [18.0, -6.0, -9.0, -2.0, 7.0, -8.0]):
        rows = dive(aerodynamics_dt=0.02, elements=6, seconds=3.0, start=start, unsteady=True)
        assert rows is not None and rows[:, 0].max() < 25.0 and rows[-1, 0] < 3.0


def test_a_wing_all_in_water_from_the_start():
    rows = dive(medium=WATER, aerodynamics_dt=0.02, elements=6, seconds=2.0)
    assert rows is not None and rows[:, 0].max() < 16.0 and rows[-1, 0] < 3.0


def test_in_air_the_glide_is_as_good_as_the_same():
    # A body in air hardly changes its motion within the time the forces are held for.
    held, moment = (dive(medium=AIR, aerodynamics_dt=0.002, implicit=i, seconds=2.0, every=2.0) for i in (True, False))
    np.testing.assert_allclose(held[:, 0], moment[:, 0], rtol=4e-3)  # the speed after 2 s
    np.testing.assert_allclose(held[:, 1], moment[:, 1], atol=0.05)  # the height, 13 m further down


def test_a_plate_sinking_in_water_comes_to_the_speed_at_which_its_weight_is_met():
    # A plate of 0.3 m x 0.6 m, flat, of 2 kg, on a rail: broadside the water holds it with
    # 0.5 * 1027 * v^2 * 0.18 * cd, cd = 1.98 * (1 - 0.41 * (1 - exp(-17 / 2))) = 1.168, which
    # is its weight of 19.62 N at 0.426 m/s. Forces in balance are those of the moment.
    model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.002"/><worldbody><body name="plate">
<joint type="slide" axis="0 0 1"/><inertial pos="0 0 0" mass="2" diaginertia="0.1 0.1 0.1"/><site name="plate"/></body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    fluids = MujocoFluids(model, surfaces=[Surface(site="plate", chord=0.3, span=0.6, fluid_medium=WATER)])
    data.qvel[0] = -3.0
    for _ in range(1500):
        fluids.apply(data)
        mujoco.mj_step(model, data)
    cd = 1.98 * (1.0 - 0.41 * (1.0 - math.exp(-17.0 / 2.0)))
    assert abs(-data.qvel[0] / math.sqrt(2.0 * 9.81 / (0.5 * 1027.0 * 0.18 * cd)) - 1.0) < 1e-3
    assert abs(data.xfrc_applied[1, 2] / 19.62 - 1.0) < 1e-3


def test_a_surface_on_a_body_fixed_to_the_world_has_the_forces_of_the_moment():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="post"><geom type="box" size="0.1 0.1 0.1"/>
<site name="blade" euler="0 -8 0"/></body></worldbody></mujoco>''')
    wrenches = []
    for implicit in (True, False):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        fluids = MujocoFluids(model, surfaces=[Surface(site="blade", chord=0.3, span=1.2, fluid_medium=WATER)], current=(-3.0, 0.0, 0.0),
                              settings=Settings(aerodynamics_implicit=implicit))
        for _ in range(12):
            fluids.apply(data)
            mujoco.mj_step(model, data)
        wrenches.append(data.xfrc_applied[1].copy())
    assert abs(wrenches[0][2]) > 100.0
    np.testing.assert_allclose(wrenches[0], wrenches[1], rtol=1e-12)
