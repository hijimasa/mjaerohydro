"""The wind and the water on robots in MuJoCo (on the CPU), described by the model's sites,
geoms and bodies, against numbers worked out by hand."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from mjaerohydro import AIR, Float, Hydro, Surface  # noqa: E402
from mjaerohydro.mujoco import MujocoFluids  # noqa: E402
from mjaerohydro.water import Extent, WaterSurface, Waves  # noqa: E402

LEVEL = WaterSurface(0.0, Waves(enabled=False), Extent(bounded=False))


def solve(f, lo=0.0, hi=50.0):
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo


def rub(v, length, skin):
    """The friction of water on a skin of the given area at v along the given length: by
    Blasius below a Reynolds number of 1e5, by the ITTC 1957 line above 1e6."""
    reynolds = max(v, 1e-9) * length / 1e-6
    tripped = min(max(math.log10(reynolds) - 5, 0.0), 1.0)
    cf = (1 - tripped) * 1.328 / math.sqrt(reynolds) + tripped * 0.075 / (math.log10(max(reynolds, 1e5)) - 2) ** 2
    return 0.5 * 1000 * v * v * skin * cf


def box(size="0.2 0.2 0.2", mass=4.0):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="0.002"/><worldbody><body name="base_link"><freejoint/>
<inertial pos="0 0 0" mass="{mass}" diaginertia="0.03 0.03 0.03"/>
<geom name="hull" type="box" size="{" ".join(str(float(x) / 2) for x in size.split())}" contype="0" conaffinity="0"/></body></worldbody></mujoco>''')


def afloat(model, density, hydro=None, **world):
    """The box of the given density against water's; hydro: its Hydro, or None for buoyancy alone."""
    floats = [Float(geom="hull", density=density, hydrodynamic=hydro is not None, hydro=hydro or Hydro())]
    return MujocoFluids(model, floats=floats, water=LEVEL, **world)


def run(model, fluids, seconds, z=0.0, push=None):
    data = mujoco.MjData(model)
    data.qpos[2] = z
    mujoco.mj_forward(model, data)
    for _ in range(int(round(seconds / model.opt.timestep))):
        fluids.apply(data)
        if push is not None:
            data.qfrc_applied[:3] = push
        mujoco.mj_step(model, data)
    return data


@pytest.mark.parametrize("hydro, balance", [
    # A 4 kg cube of twice the water's density: its weight less its buoyancy is 19.62 N, and
    # the water's pressure on the face it goes on is 1/2 1000 1.05 0.04 v2 = 21 v2. The
    # water's friction is on the four faces along the motion, 0.16 m2.
    (None, lambda v: 19.62 - 21 * v * v),
    (Hydro(), lambda v: 19.62 - 21 * v * v - rub(v, 0.2, 0.16)),
])
def test_a_heavy_cube_sinks_at_the_speed_the_forces_balance_at(hydro, balance):
    model = box()
    data = run(model, afloat(model, 2.0, hydro), 8.0, z=-2.0)
    assert abs(data.qvel[2] + solve(balance)) < 2e-3


def test_a_light_cube_rises_against_the_pressure_on_its_top():
    model = box()
    data = run(model, afloat(model, 0.5, Hydro()), 6.0, z=-40.0)
    assert abs(data.qvel[2] - solve(lambda v: 39.24 - 21 * v * v - rub(v, 0.2, 0.16))) < 2e-3


@pytest.mark.parametrize("hydro", [None, Hydro()])
def test_a_box_pushed_level_meets_the_friction_of_the_water(hydro):
    # Neither floating nor sinking, 0.4 x 0.2 x 0.1, 10 N along x, against the pressure on
    # the face of 0.02 m2 (1/2 1000 1.05 0.02 v2) and the friction on the four faces along
    # the motion, 0.24 m2: at a Reynolds number of 4e5, between Blasius's and the ITTC line.
    def balance(v):
        return 10.0 - 10.5 * v * v - (rub(v, 0.4, 0.24) if hydro else 0.0)

    model = box("0.4 0.2 0.1")
    data = run(model, afloat(model, 1.0, hydro), 12.0, z=-5.0, push=(10.0, 0.0, 0.0))
    assert abs(data.qvel[0] - solve(balance)) < 2e-3
    assert abs(data.qvel[1]) < 1e-6 and abs(data.qvel[2]) < 1e-6


def test_a_box_of_half_the_waters_density_floats_half_under():
    model = box("0.4 0.2 0.1")
    data = run(model, afloat(model, 0.5, Hydro()), 5.0, z=0.0)  # put there, it stays
    assert abs(data.qpos[2]) < 1e-9 and abs(data.qvel[2]) < 1e-9
    data = run(model, afloat(model, 0.5, Hydro()), 20.0, z=0.5)  # dropped, it ends up bobbing about there
    assert abs(data.qpos[2]) < 0.01 and abs(data.qvel[2]) < 0.1


def test_a_drifting_box_goes_with_the_current():
    model = box("0.4 0.2 0.1")
    # Half under, it shows the current half of 0.02 m2 along x and half of 0.04 m2 along y:
    # along each the drag is k u2 against what it is behind by, u, which falls as
    # 1 / (1 / u0 + k t / m).
    # (The air goes with the water here: still air would hold the half above the water back.)
    data = run(model, afloat(model, 0.5, current=(0.5, -0.2, 0.0), wind=(0.5, -0.2, 0.0)), 30.0)
    # (With the water it takes along, half of 1.01 kg along x and of 3.19 kg along y.)
    behind = [1 / (1 / u0 + 0.5 * 1000 * 1.05 * 0.5 * area * 30.0 / (4 + taken / 2)) for u0, area, taken in ((0.5, 0.02, 1.01), (0.2, 0.04, 3.19))]
    # (To 2e-3: the drag is on the half that is under, which heels it a little.)
    np.testing.assert_allclose(data.qvel[:2], [0.5 - behind[0], -0.2 + behind[1]], atol=2e-3)
    assert max(behind) < 0.03


CAMBER = 0.5 * 3.141592653589793 * 4.0 / 57.29577951308232  # the camber's moment, nose down: pi/2 times the angle of no lift
WING = dict(body="base_link", chord=0.6, span=1.8, zero_lift_aoa=-4.0, stall_angle_high_air=20.0, stall_angle_low_air=-20.0,
            stall_angle_high_water=16.0, stall_angle_low_water=-16.0, skin_friction_air=0.015, skin_friction_water=0.0075)
WING_MODEL = '''<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody><body name="base_link" pos="0 0 %g"><freejoint/>
<inertial pos="0 0 0" mass="2000" diaginertia="900 900 900"/></body></worldbody></mujoco>'''


def test_a_wing_in_a_head_wind():
    # 0.5 * 1.225 * 20^2 * 1.08 m2 = 264.6 N a unit of coefficient: lift 0.226772, drag 0.025383.
    model = mujoco.MjModel.from_xml_string(WING_MODEL % 5.0)
    fluids = MujocoFluids(model, surfaces=[Surface(fluid_medium=AIR, **WING)], wind=(-20.0, 0.0, 0.0))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(100):  # the vertical force is smoothed over 0.1 s
        fluids.apply(data)
        data.time += model.opt.timestep
    np.testing.assert_allclose(data.xfrc_applied[1, :3], [-6.7162, 0.0, 60.004], atol=2e-3)
    np.testing.assert_allclose(data.xfrc_applied[1, 3:], [0.0, 264.6 * 0.6 * (0.018238 + CAMBER), 0.0], atol=2e-3)


def test_a_wing_under_water_meets_the_current():
    # On "auto", 3 m under: in water of 1027 kg/m3, stalling at 16 degrees, half the friction.
    model = mujoco.MjModel.from_xml_string(WING_MODEL % -3.0)
    fluids = MujocoFluids(model, surfaces=[Surface(**WING)], water=LEVEL, current=(-2.0, 0.0, 0.0))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(100):
        fluids.apply(data)
    q = 0.5 * 1027.0 * 4.0 * 1.08
    cl, cd, _ = (float(c[0, 0]) for c in fluids.fluids.aero.coefficients(0.0))
    np.testing.assert_allclose(data.xfrc_applied[1, :3], [-q * cd, 0.0, q * cl], atol=1e-2)
    assert abs(q * cl - 503.05) < 0.01 and abs(q * cd - 39.67) < 0.01  # as worked out by hand


# ---- described by the model's own sites and geoms ------------------------------------------

NATIVE = '''<mujoco><option timestep="0.002" gravity="0 0 %s"/><worldbody><body name="craft" pos="0 0 %s"><freejoint/>
<inertial pos="0 0 0" mass="%s" diaginertia="%s"/>
<geom name="hull" type="%s" size="%s" contype="0" conaffinity="0"/>
<site name="wing" pos="0 2 0"/></body></worldbody></mujoco>'''


def test_a_surface_on_a_site():
    model = mujoco.MjModel.from_xml_string(NATIVE % (0, 5.0, 2000, "900 900 900", "box", "0.1 0.1 0.1"))
    wing = Surface(site="wing", chord=0.6, span=1.8, zero_lift_aoa=-4.0, stall_angle_high_air=20.0, stall_angle_low_air=-20.0,
                   skin_friction_air=0.015, fluid_medium=AIR)
    fluids = MujocoFluids(model, surfaces=[wing], wind=(-20.0, 0.0, 0.0))
    assert not fluids.notes
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(100):
        fluids.apply(data)
    np.testing.assert_allclose(data.xfrc_applied[1, :3], [-6.7162, 0.0, 60.004], atol=2e-3)
    np.testing.assert_allclose(data.xfrc_applied[1, 3:], [2.0 * 60.004, 264.6 * 0.6 * (0.018238 + CAMBER), 2.0 * 6.7162], atol=5e-3)


@pytest.mark.parametrize("kind, size, volume", [("box", "0.1 0.1 0.1", 0.008), ("sphere", "0.1", 4.0 / 3.0 * math.pi * 1e-3),
                                                 ("cylinder", "0.1 0.15", math.pi * 0.01 * 0.3)])
def test_a_geom_all_under_water_is_pushed_up_by_the_water_it_displaces(kind, size, volume):
    from mjaerohydro import FROM_GEOMETRY

    # (As heavy as that water, so that it stays where it is: one that speeds up is held back
    # by the water it takes along.)
    model = mujoco.MjModel.from_xml_string(NATIVE % (-9.81, -3.0, 1000.0 * volume, "0.03 0.03 0.03", kind, size))
    fluids = MujocoFluids(model, floats=[Float(geom="hull", mode=FROM_GEOMETRY)], water=LEVEL)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fluids.apply(data)
    np.testing.assert_allclose(data.xfrc_applied[1, :3], [0.0, 0.0, 1000.0 * volume * 9.81], rtol=1e-9, atol=1e-9)


def test_a_float_named_by_its_body():
    model = mujoco.MjModel.from_xml_string(NATIVE % (-9.81, -2.0, 4, "0.03 0.03 0.03", "box", "0.1 0.1 0.1"))
    data = run(model, MujocoFluids(model, floats=[Float(body="craft", density=2.0, hydrodynamic=True)], water=LEVEL), 8.0, z=-2.0)
    assert abs(data.qvel[2] + solve(lambda v: 19.62 - 21 * v * v - rub(v, 0.2, 0.16))) < 2e-3


def test_what_cannot_be_found_is_left_out_with_a_note():
    model = mujoco.MjModel.from_xml_string(NATIVE % (-9.81, 0.0, 4, "0.03 0.03 0.03", "capsule", "0.1 0.15"))
    fluids = MujocoFluids(model, surfaces=[Surface(site="nowhere")], floats=[Float(geom="hull")])
    assert len(fluids.notes) == 2 and "nowhere" in fluids.notes[0] and "neither" in fluids.notes[1]
    fluids.apply(mujoco.MjData(model))  # nothing to do, and no harm


def test_a_mesh_geom_floats_by_its_own_volume():
    from mjaerohydro import FROM_GEOMETRY

    # A box 0.4 x 0.2 x 0.1 as a mesh, given off its middle: MuJoCo moves a mesh to its own
    # centre and puts the difference into the geom's place. (As heavy as the water it
    # displaces and hard to turn, so that it stays as it is.)
    corners = " ".join(f"{x} {y} {z}" for x in (0.1, 0.5) for y in (0.0, 0.2) for z in (-0.3, -0.2))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><asset><mesh name="block" vertex="{corners}"/></asset><worldbody>
<body name="craft" pos="0 0 -3"><freejoint/><inertial pos="0 0 0" mass="8" diaginertia="3e6 3e6 3e6"/>
<geom name="hull" type="mesh" mesh="block" contype="0" conaffinity="0"/></body></worldbody></mujoco>''')
    fluids = MujocoFluids(model, floats=[Float(geom="hull", mode=FROM_GEOMETRY)], water=LEVEL)
    assert not fluids.notes
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fluids.apply(data)
    lift = 1000.0 * 0.008 * 9.81
    np.testing.assert_allclose(data.xfrc_applied[1, :3], [0.0, 0.0, lift], rtol=1e-6, atol=1e-5)
    # The push is at the block's middle, (0.3, 0.1, -0.25) from the body's.
    np.testing.assert_allclose(data.xfrc_applied[1, 3:], [0.1 * lift, -0.3 * lift, 0.0], rtol=1e-6, atol=1e-6)


def test_many_environments_on_torch_are_each_the_one_on_numpy():
    torch = pytest.importorskip("torch")
    from mjaerohydro import Extent, TorchBackend, Water, Waves
    from mjaerohydro.mujoco import build

    model = mujoco.MjModel.from_xml_string(NATIVE % (-9.81, 0.02, 4, "0.03 0.03 0.03", "box", "0.1 0.1 0.1"))
    surfaces, floats = [Surface(site="wing", chord=0.3, span=1.6, fluid_medium=AIR)], [Float(geom="hull", density=0.4, hydrodynamic=True)]
    world = dict(water=Water(0.0, Waves(), Extent(bounded=False)), wind=(4.0, 1.0, 0.0), current=(0.3, 0.0, 0.0))  # a numpy Water
    data = mujoco.MjData(model)
    data.qvel[:] = [0.5, 0.1, -0.3, 0.2, -0.1, 0.3]
    mujoco.mj_forward(model, data)
    one = MujocoFluids(model, surfaces, floats, **world).wrench(data)
    many, notes = build(model, surfaces, floats, num_envs=5, backend=TorchBackend("cpu", torch.float64), **world)
    n = model.nbody
    state = {k: torch.as_tensor(np.broadcast_to(v, (5,) + v.shape).copy()) for k, v in dict(
        xpos=data.xpos, xipos=data.xipos, subtree_com=data.subtree_com, xmat=data.xmat.reshape(n, 3, 3),
        ximat=data.ximat.reshape(n, 3, 3), cvel=data.cvel).items()}
    got = many.wrench(state, torch.zeros(5, dtype=torch.float64)).numpy()
    assert not notes and np.abs(one).max() > 1.0
    np.testing.assert_allclose(got, np.broadcast_to(one, got.shape), rtol=1e-9, atol=1e-9)


def test_a_fin_in_water_starts_as_slowly_as_the_water_it_takes_along_lets_it():
    # A plate of 0.2 m x 0.5 m in water takes pi * 0.1^2 * 0.5 * 1027 = 16.1 kg along, on a body
    # of 2 kg. Pushed square to itself with 2 N it gains 2 / 18.1 = 0.11 m/s a second, not 1.
    # (The site is a quarter of the chord ahead of the body's middle: the water pushes back at the
    # middle of the chord, and the plate does not turn.)
    from mjaerohydro import NONE, WATER

    model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody><body name="fin"><freejoint/>
<inertial pos="0 0 0" mass="2" diaginertia="0.1 0.1 0.1"/><site name="plate" pos="0.05 0 0"/></body></worldbody></mujoco>''')
    plate = Surface(site="plate", chord=0.2, span=0.5, fluid_medium=WATER, num_elements=4, induced_velocity_model=NONE,
                    enable_unsteady_effects=True, enable_wagner_lag=False)
    fluids = MujocoFluids(model, surfaces=[plate])
    data = mujoco.MjData(model)
    speeds = {}
    for step in range(1, 151):
        fluids.apply(data)
        data.qfrc_applied[2] = 2.0
        mujoco.mj_step(model, data)
        speeds[step] = data.qvel[2]
    gained = (speeds[150] - speeds[50]) / 0.2  # (after the first steps, in which the water has yet to be felt)
    assert abs(gained / (2.0 / (2.0 + math.pi * 0.01 * 0.5 * 1027.0)) - 1.0) < 0.1
    assert speeds[150] < 0.1
