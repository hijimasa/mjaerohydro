"""Propellers and rotors: against momentum theory, the classic rotor formulas, and what has
to be so by the propeller's shape."""
import dataclasses
import math

import numpy as np
import pytest

from mjaerohydro import AIR, WATER, Propeller
from mjaerohydro.propeller import Propellers, coefficients, section

PROP = Propeller(diameter=0.254, pitch=0.119, blades=2, chord=0.02)  # 10 x 4.7 inches
# Without drag, and of so many narrow blades that none is lost at their tips: what the
# formulas of the books are for.
IDEAL = dataclasses.replace(PROP, blades=400, chord=0.02 / 200, drag_coefficient=0.0, stall_angle=80.0, hub=0.02)


def forces(spec, speed, velocity=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0), under=0.0, **flows):
    props = Propellers([spec])
    props.set_speed(speed)
    force, moment = props.forces(np.array(axis, dtype=float).reshape(1, 1, 3), np.array(velocity, dtype=float).reshape(1, 1, 3), under=under, **flows)
    return force[0, 0], moment[0, 0]


def test_a_section_below_the_stall_and_with_the_flow_off():
    lift, drag = section(PROP, np.radians([0.0, 5.0, -5.0, 90.0, 45.0, 180.0, 175.0]))
    np.testing.assert_allclose(lift[:3], [0.0, 2 * math.pi * math.radians(5.0), -2 * math.pi * math.radians(5.0)], atol=1e-12)
    np.testing.assert_allclose(drag[:3], 0.015)
    np.testing.assert_allclose([lift[3], drag[3]], [0.0, 2.015], atol=1e-12)  # square to the flow: a plate
    np.testing.assert_allclose([lift[4], drag[4]], [1.0, 1.015], atol=1e-12)
    assert abs(lift[5]) < 1e-12 and lift[6] < 0.0  # from behind: a plate still
    arched = dataclasses.replace(PROP, zero_lift_aoa=-3.0)
    assert section(arched, 0.0)[0] == pytest.approx(2 * math.pi * math.radians(3.0))
    assert section(arched, 0.0, backwards=True)[0] == pytest.approx(-2 * math.pi * math.radians(3.0))


def test_standing_still_it_draws_the_air_through_as_the_rotor_formula_says():
    # Blade elements and momentum for a rotor that hovers (small angles): the inflow at r,
    # against the tip's speed, is s a / 16 (sqrt(1 + 32 theta r / (s a)) - 1), s the blades'
    # area against the disc's, and the thrust 4 times the sum of its square times r.
    spec = dataclasses.replace(IDEAL, pitch=0.03, hub=0.2)
    R, solidity = 0.127, 400 * (0.02 / 200) / (math.pi * 0.127)
    r = np.linspace(spec.hub, 1.0, 20001)
    r = 0.5 * (r[1:] + r[:-1])
    theta = np.arctan(0.03 / (2 * math.pi * r * R))
    inflow = solidity * 2 * math.pi / 16 * (np.sqrt(1 + 32 * theta * r / (solidity * 2 * math.pi)) - 1)
    thrust = 4 * np.sum(inflow ** 2 * r) * (r[1] - r[0])  # against rho A (w R)^2
    kt = coefficients(spec, 0.0)[0]
    # (To 3 %: the formula leaves the swirl out and takes the angles as small.)
    assert kt / (math.pi ** 3 / 4) == pytest.approx(thrust, rel=0.03)


def test_without_drag_it_stands_still_on_the_power_momentum_asks_for():
    # T^1.5 / sqrt(2 rho A) at the least, and with the thrust not even over the disc a little more.
    kt, kq = coefficients(IDEAL, 0.0)
    merit = kt ** 1.5 / (2 * math.pi * kq) / math.sqrt(math.pi / 2)
    assert 0.85 < merit < 1.0
    kt, kq = coefficients(PROP, 0.0)
    assert 0.5 < kt ** 1.5 / (2 * math.pi * kq) / math.sqrt(math.pi / 2) < 0.8  # as propellers of this size are


def test_going_as_fast_as_its_pitch_it_pushes_nothing():
    # Every piece of the blade then cuts the air edge on.
    kt, kq = coefficients(IDEAL, [0.119 / 0.254])
    assert abs(kt[0]) < 1e-3 and abs(kq[0]) < 1e-4
    assert coefficients(IDEAL, 0.0)[0] > 0.05


@pytest.mark.parametrize("J", [0.15, 0.25, 0.35])
def test_going_ahead_it_is_no_better_than_a_disc_that_speeds_the_air_up_evenly(J):
    # Froude: 2 / (1 + sqrt(1 + T / (1/2 rho V^2 A))).
    for spec, least in ((IDEAL, 0.93), (PROP, 0.5)):
        kt, kq = coefficients(spec, J)
        ideal = 2 / (1 + math.sqrt(1 + 8 * kt / (math.pi * J * J)))
        efficiency = J * kt / (2 * math.pi * kq)
        assert least * ideal < efficiency < ideal


def test_what_goes_through_the_disc():
    from mjaerohydro.propeller import _through

    v = np.linspace(-3.0, 3.0, 6001)
    for along in (0.0, 1.0, -1.0, 0.3):
        for across in (0.0, 0.7):
            for loss in (1.0, 0.6):
                carried = _through(v, along, across, loss)
                assert np.all(np.diff(carried) > 0.0)  # more with more induced velocity, always: one answer
                assert np.max(np.diff(carried)) < 0.03  # and no jump
    # Glauert's, where the flow goes one way through the disc: climbing, standing, with a flow across ...
    np.testing.assert_allclose(_through(np.array([0.5]), 1.0, 0.0, 1.0), 0.5 * 1.5)
    np.testing.assert_allclose(_through(np.array([0.5]), 0.0, 0.0, 1.0), 0.25)
    np.testing.assert_allclose(_through(np.array([0.5]), 1.0, 2.0, 1.0), 0.5 * math.sqrt(4.0 + 1.5 ** 2))
    # ... and braking a flow by less than 0.4 of it: v (|V| - v).
    np.testing.assert_allclose(_through(np.array([-0.3]), 1.0, 0.0, 1.0), -0.3 * 0.7)
    np.testing.assert_allclose(_through(np.array([0.3]), -1.0, 0.0, 1.0), 0.3 * 0.7)
    # With no flow through the disc left (v = |V|): half the flow's pressure twice over, as measured.
    np.testing.assert_allclose(_through(np.array([1.0]), -1.0, 0.0, 1.0), 0.5)


def test_thrust_and_torque_go_with_the_density_and_the_square_of_the_speed():
    kt, kq = coefficients(PROP, 0.0)
    n = 80.0
    force, moment = forces(PROP, 2 * math.pi * n)
    np.testing.assert_allclose(force, [0.0, 0.0, kt * 1.225 * n * n * 0.254 ** 4], atol=1e-9)
    np.testing.assert_allclose(moment, [0.0, 0.0, -kq * 1.225 * n * n * 0.254 ** 5], atol=1e-12)  # held back, against its turning
    wet, _ = forces(PROP, 2 * math.pi * n, under=1.0)
    assert wet[2] == pytest.approx(force[2] * 1000.0 / 1.225)
    half, _ = forces(PROP, 2 * math.pi * n, under=0.5)
    assert half[2] == pytest.approx(0.5 * (wet[2] + force[2]))
    twice, _ = forces(PROP, 4 * math.pi * n)
    assert twice[2] == pytest.approx(4 * force[2])


def test_one_made_to_turn_the_other_way_pushes_the_same_and_twists_the_other_way():
    left = dataclasses.replace(PROP, turns=-1)
    f1, m1 = forces(PROP, 500.0, velocity=(3.0, 1.0, 0.5))
    f2, m2 = forces(left, 500.0, velocity=(3.0, 1.0, 0.5))
    np.testing.assert_allclose(f2, f1, atol=1e-12)
    assert m2[2] == pytest.approx(-m1[2]) and m1[2] < 0.0
    np.testing.assert_allclose(m2[:2], -m1[:2], atol=1e-12)


def test_turned_backwards_it_pushes_backwards():
    ahead, twist = forces(PROP, 500.0)
    back, untwist = forces(PROP, -500.0)
    np.testing.assert_allclose(back, -ahead, atol=1e-12)  # flat sections: as well one way as the other
    np.testing.assert_allclose(untwist, -twist, atol=1e-12)
    arched = dataclasses.replace(PROP, zero_lift_aoa=-3.0)
    assert forces(arched, 500.0)[0][2] > ahead[2] > -forces(arched, -500.0)[0][2] > 0.0  # an arched one better ahead, worse back


def test_a_flow_from_the_side_holds_it_back_and_tips_it():
    n = 80.0
    still, _ = forces(PROP, 2 * math.pi * n)
    force, moment = forces(PROP, 2 * math.pi * n, velocity=(8.0, 0.0, 0.0))
    assert force[0] < -0.01 and abs(force[1]) < 1e-12  # against its going
    assert force[2] > still[2]  # and more thrust: the disc meets more air
    # Turning by the right hand about z and going along x, the blade on the right (-y) goes
    # against the air and lifts more: the disc is tipped over to the left, about -x.
    assert moment[0] < -1e-3 and abs(moment[1]) < 1e-12
    # Far faster than the air it draws through, that is T / (2 rho A V) (Glauert), and the
    # thrust is that of the blades in it; here: it only has to be less than standing still's.
    wind, _ = forces(PROP, 2 * math.pi * n, wind=(-8.0, 0.0, 0.0))
    np.testing.assert_allclose(wind, force, atol=1e-12)  # the wind is as good as its own going


def test_any_way_the_axis_points():
    rng = np.random.default_rng(3)
    f0, m0 = forces(PROP, 400.0, velocity=(2.0, 0.0, 1.0))
    for _ in range(5):
        q = rng.normal(size=4)
        w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        f, m = forces(PROP, 400.0, velocity=R @ [2.0, 0.0, 1.0], axis=R @ [0.0, 0.0, 1.0])
        np.testing.assert_allclose(f, R @ f0, atol=1e-9)
        np.testing.assert_allclose(m, R @ m0, atol=1e-9)


def test_one_that_does_not_turn_is_dragged_by_the_flow():
    force, moment = forces(PROP, 0.0, velocity=(0.0, 0.0, -10.0))  # falling flat
    # Its blades are plates at their pitch to the flow: of the blades' area, at most twice
    # the flow's pressure on it.
    area = 2 * 0.02 * 0.127 * (1 - 0.15)
    assert 0.3 * 2 * 0.5 * 1.225 * 100 * area < force[2] < 2.02 * 0.5 * 1.225 * 100 * area
    assert moment[2] != 0.0  # and it is turned, as a windmill is
    assert np.all(forces(PROP, 0.0)[0] == 0.0)


def test_how_much_of_the_disc_is_under_water():
    props = Propellers([PROP, dataclasses.replace(PROP, fluid_medium=AIR), dataclasses.replace(PROP, fluid_medium=WATER)])
    upright = np.array([[[1.0, 0.0, 0.0]] * 3])  # the disc stands
    at = lambda z: props.share_under(np.array([[[0.0, 0.0, z]] * 3]), upright, 0.0)[0]
    np.testing.assert_allclose(at(0.0), [0.5, 0.0, 1.0])
    np.testing.assert_allclose(at(-0.0635), [0.75, 0.0, 1.0])
    np.testing.assert_allclose(at(0.2), [0.0, 0.0, 1.0])
    flat = np.array([[[0.0, 0.0, 1.0]] * 3])
    np.testing.assert_allclose(props.share_under(np.array([[[0.0, 0.0, -0.01]] * 3]), flat, 0.0)[0], [1.0, 0.0, 1.0])


def test_many_environments_on_torch_are_each_the_one_on_numpy():
    torch = pytest.importorskip("torch")
    from mjaerohydro import TorchBackend

    rng = np.random.default_rng(5)
    B = 6
    specs = [PROP, dataclasses.replace(PROP, turns=-1, zero_lift_aoa=-2.0)]
    axis = rng.normal(size=(B, 2, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    velocity, speed, under = rng.normal(size=(B, 2, 3)) * 4, rng.normal(size=(B, 2)) * 400, rng.uniform(size=(B, 2))
    one = Propellers(specs, B)
    one.set_speed(speed)
    f, m = one.forces(axis, velocity, (1.0, 0.0, 0.0), (0.0, 0.3, 0.0), under)
    backend = TorchBackend()
    many = Propellers(specs, B, backend)
    many.set_speed(backend.array(speed))
    ft, mt = many.forces(backend.array(axis), backend.array(velocity), (1.0, 0.0, 0.0), (0.0, 0.3, 0.0), backend.array(under))
    np.testing.assert_allclose(ft.numpy(), f, atol=1e-9)
    np.testing.assert_allclose(mt.numpy(), m, atol=1e-12)


# ---- in MuJoCo ----------------------------------------------------------------------------

QUAD = '''<mujoco><option timestep="0.002"/><worldbody><body name="quad" pos="0 0 2"><freejoint/>
<geom type="box" size="0.05 0.05 0.02" mass="0.8"/>
<site name="p0" pos="0.15 0.15 0.03"/><site name="p1" pos="-0.15 0.15 0.03"/>
<site name="p2" pos="-0.15 -0.15 0.03"/><site name="p3" pos="0.15 -0.15 0.03"/>
</body></worldbody></mujoco>'''


def quad():
    mujoco = pytest.importorskip("mujoco")
    from mjaerohydro.mujoco import MujocoFluids

    model = mujoco.MjModel.from_xml_string(QUAD)
    fluids = MujocoFluids(model, propellers=[dataclasses.replace(PROP, site=f"p{i}", turns=1 if i % 2 == 0 else -1) for i in range(4)])
    return mujoco, model, fluids


def hover_speed(mass=0.8):
    return 2 * math.pi * math.sqrt(mass * 9.81 / 4 / (coefficients(PROP, 0.0)[0] * 1.225 * 0.254 ** 4))


def test_four_rotors_hold_a_body_up_and_do_not_turn_it():
    mujoco, model, fluids = quad()
    assert fluids.notes == []
    fluids.set_propeller_speed(hover_speed())
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(1000):
        fluids.apply(data)
        mujoco.mj_step(model, data)
    np.testing.assert_allclose(data.qpos[:3], [0.0, 0.0, 2.0], atol=1e-9)
    np.testing.assert_allclose(data.qvel, 0.0, atol=1e-9)


def test_two_rotors_faster_than_the_other_two_turn_it_about_its_axis_or_tip_it():
    mujoco, model, fluids = quad()
    w = hover_speed()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fluids.set_propeller_speed([1.1 * w, 0.9 * w, 1.1 * w, 0.9 * w])  # those that turn by the right hand faster
    fluids.apply(data)
    kq = coefficients(PROP, 0.0)[1]
    n = w / (2 * math.pi)
    np.testing.assert_allclose(data.xfrc_applied[1, 3:], [0.0, 0.0, -2 * (1.21 - 0.81) * kq * 1.225 * n * n * 0.254 ** 5], atol=1e-12)
    fluids.set_propeller_speed([1.1 * w, 1.1 * w, 0.9 * w, 0.9 * w])  # those on the left (+y) faster
    fluids.apply(data)
    lift = 0.8 * 9.81 / 4
    np.testing.assert_allclose(data.xfrc_applied[1, 3:], [2 * (1.21 - 0.81) * lift * 0.15, 0.0, 0.0], atol=1e-9)
    assert data.xfrc_applied[1, 2] == pytest.approx(2 * (1.21 + 0.81) * lift)


def test_falling_it_is_held_more_and_rising_less():
    mujoco, model, fluids = quad()
    fluids.set_propeller_speed(hover_speed())
    lift = []
    for speed in (-2.0, 0.0, 2.0):
        data = mujoco.MjData(model)
        data.qvel[2] = speed
        mujoco.mj_forward(model, data)
        fluids.reset()
        fluids.apply(data)
        lift.append(data.xfrc_applied[1, 2])
    assert lift[0] > lift[1] > lift[2] > 0.0
    assert lift[1] == pytest.approx(0.8 * 9.81)


def test_a_propeller_on_a_hinge_turns_as_the_hinge_does():
    mujoco = pytest.importorskip("mujoco")
    from mjaerohydro.mujoco import MujocoFluids

    model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody>
<body name="hull"><freejoint/><geom type="box" size="0.3 0.1 0.1" mass="2000"/>
<body name="screw" pos="-0.35 0 0"><joint name="shaft" type="hinge" axis="-1 0 0"/><geom type="cylinder" size="0.05 0.01" euler="0 90 0" mass="0.1"/>
<site name="screw" euler="0 90 0"/></body></body></worldbody></mujoco>''')
    spec = Propeller(site="screw", joint="shaft", diameter=0.1, pitch=0.1, blades=3, chord=0.03, fluid_medium=WATER)
    fluids = MujocoFluids(model, propellers=[spec])
    assert fluids.notes == []
    screw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "screw")
    kt, kq = coefficients(spec, 0.0)
    for turning in (-120.0, 120.0):  # the hinge is about -x: turning it backwards turns the screw by the right hand about x
        data = mujoco.MjData(model)
        data.qvel[6] = turning
        mujoco.mj_forward(model, data)
        fluids.reset()
        fluids.apply(data)
        way = -1.0 if turning > 0 else 1.0
        n = 120.0 / (2 * math.pi)
        np.testing.assert_allclose(data.xfrc_applied[screw, :3], [way * kt * 1000 * n * n * 0.1 ** 4, 0.0, 0.0], atol=1e-9)
        # The water holds the screw's turning back - the screw itself, and through the hinge whatever drives it.
        np.testing.assert_allclose(data.xfrc_applied[screw, 3:], [-way * kq * 1000 * n * n * 0.1 ** 5, 0.0, 0.0], atol=1e-9)
        assert data.xfrc_applied[screw, 3] * (-turning) < 0.0  # against the turning about x, which is -turning


def test_a_propeller_that_cannot_be_found_is_left_out_with_a_note():
    mujoco, model, _ = quad()
    from mjaerohydro.mujoco import MujocoFluids

    fluids = MujocoFluids(model, propellers=[dataclasses.replace(PROP, site="p0"), dataclasses.replace(PROP, site="nowhere"),
                                             dataclasses.replace(PROP, site="p1", joint="none")])
    assert len(fluids.notes) == 2 and "nowhere" in fluids.notes[0] and "none" in fluids.notes[1]
    fluids.set_propeller_speed([100.0])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fluids.apply(data)
    assert data.xfrc_applied[1, 2] > 0.0
