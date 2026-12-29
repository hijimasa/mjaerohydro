"""A wing in blade elements (PRANDTL, SIMPLE_WAKE) against what lifting line theory says.

An elliptic wing has the same downwash all along its span, w / V = CL / (pi AR), lifts
CL = a0 alpha / (1 + a0 / (pi AR)) and has the induced drag CL^2 / (pi AR); a rectangular
one lifts a little less and drags a little more."""
import dataclasses
import math

import numpy as np
import pytest

from mjaerohydro.aero import MOMENTUM, NONE, PRANDTL, SIMPLE_WAKE, AeroSurfaces, SurfaceSpec, lifting_line

A0 = 6.28
WING = SurfaceSpec(chord=0.3, span=1.8, lift_slope=A0, num_elements=12, induced_velocity_model=PRANDTL,
                   max_induced_velocity_iterations=12, induced_velocity_relaxation=1.0)  # aspect ratio 6
AR, AREA, Q = 6.0, 0.54, 0.5 * 1.225 * 15.0**2
ALPHA = math.radians(4.0)


def flight(backend, spec, alpha=ALPHA, speed=15.0, roll_rate=0.0, steps=1, num_envs=1, dt=0.02):
    """The wing nose up by alpha in still air: (lift, drag, roll torque) of each environment
    after 'steps' evaluations, and the surfaces."""
    xp = backend
    surfaces = AeroSurfaces([spec], num_envs=num_envs, backend=backend)
    many = lambda v: xp.array(np.broadcast_to(np.array(v, dtype=float), (num_envs, 1, 3)).copy())
    forward, up = [math.cos(alpha), 0.0, math.sin(alpha)], [-math.sin(alpha), 0.0, math.cos(alpha)]
    turning = many([roll_rate * forward[0], 0.0, roll_rate * forward[2]])  # about the wing's own length
    for _ in range(steps):
        force, torque = surfaces.calculate(many([-speed, 0.0, 0.0]), many(forward), many([0.0, 1.0, 0.0]), many(up), many([0.0, 0.0, 0.0]),
                                           dt, turning)
    force, torque = xp.to_numpy(force)[:, 0], xp.to_numpy(torque)[:, 0]
    return force[:, 2], -force[:, 0], torque @ np.array(forward), surfaces


def test_an_elliptic_wing_has_the_downwash_and_the_lift_of_the_theory():
    n, span, root = 200, 6.0, 1.0
    y = (np.arange(n) + 0.5) / n * span - 0.5 * span
    chord = root * np.sqrt(1.0 - (2.0 * y / span) ** 2)
    ar = span * span / (math.pi / 4.0 * root * span)
    downwash, solve = lifting_line(y, np.full(n, span / n), chord, A0)
    # Below the stall the circulations are found in one go: Gamma = solve @ (1/2 V c a0 alpha).
    speed, alpha = 10.0, 0.1
    circulation = solve @ (0.5 * speed * chord * A0 * alpha)
    cl = 2.0 * np.sum(circulation * span / n) / (speed * math.pi / 4.0 * root * span)
    want = A0 * alpha / (1.0 + A0 / (math.pi * ar))
    assert abs(cl / want - 1.0) < 0.01
    wash = (downwash @ circulation) / speed
    inner = np.abs(y) < 0.4 * span
    np.testing.assert_allclose(wash[inner], want / (math.pi * ar), rtol=0.02)
    induced_drag = 2.0 * np.sum(circulation * wash * span / n) / (speed * math.pi / 4.0 * root * span)
    assert abs(induced_drag / (want * want / (math.pi * ar)) - 1.0) < 0.02


def test_a_rectangular_wing_lifts_a_little_less_than_an_elliptic_one(backend):
    lift, drag, roll, _ = flight(backend, dataclasses.replace(WING, num_elements=48))
    cl = lift[0] / (Q * AREA)
    elliptic = A0 * ALPHA / (1.0 + A0 / (math.pi * AR))
    # Glauert's tau of 0.16 at this aspect ratio: a lift slope of a0 / (1 + a0 / (pi AR) * (1 + tau)).
    assert abs(cl / (A0 * ALPHA / (1.0 + A0 / (math.pi * AR) * 1.16)) - 1.0) < 0.01 and cl < elliptic
    # The drag: the friction and the section's own, and the lift turned back by the downwash.
    profile = 0.02 + 0.01 * ALPHA**2
    induced = drag[0] / (Q * AREA) - profile
    assert 1.02 < induced / (cl * cl / (math.pi * AR)) < 1.08  # (Glauert's delta: 0.05)
    assert abs(roll[0]) < 1e-9 * lift[0]


def test_a_few_elements_are_close_to_many(backend):
    few = flight(backend, dataclasses.replace(WING, num_elements=6))[0][0]
    some = flight(backend, WING)[0][0]
    many = flight(backend, dataclasses.replace(WING, num_elements=48))[0][0]
    assert abs(some / many - 1.0) < 0.015 and abs(few / many - 1.0) < 0.03


@pytest.mark.parametrize("model", [PRANDTL, SIMPLE_WAKE])
@pytest.mark.parametrize("taper", [1.0, 0.5])
def test_a_wing_in_level_flight_is_not_rolled(backend, model, taper):
    spec = dataclasses.replace(WING, induced_velocity_model=model, taper_ratio=taper, twist_root=2.0, twist_tip=-1.0, num_elements=7)
    lift, _, roll, surfaces = flight(backend, spec, steps=5)
    assert lift[0] > 10.0 and abs(roll[0]) < 1e-9 * lift[0]
    cl = backend.to_numpy(surfaces.state["e_cl"])[0, 0]
    np.testing.assert_allclose(cl, cl[::-1], rtol=1e-9)  # the same on both sides


def test_the_lift_falls_off_towards_the_tips(backend):
    _, _, _, surfaces = flight(backend, WING)
    cl = backend.to_numpy(surfaces.state["e_cl"])[0, 0]
    assert np.all(np.diff(cl[:6]) > 0.0) and cl[0] < 0.8 * cl[5]
    section = A0 * ALPHA  # what the section would lift alone
    assert cl[5] < 0.85 * section


def test_rolling_is_damped_and_without_induced_velocities_as_much(backend):
    # A wing rolling to the right: the wing going down lifts more. The downwash takes some of
    # that away; elements without induced velocities are held as much, for they feel only the
    # share of the difference that the downwash would leave.
    alone = flight(backend, dataclasses.replace(WING, induced_velocity_model=NONE), roll_rate=1.0)[2][0]
    line = flight(backend, WING, roll_rate=1.0)[2][0]
    assert line < -1.0 and abs(alone / line - 1.0) < 0.03


def test_a_simple_wake_comes_to_the_lifting_line_in_time(backend):
    spec = dataclasses.replace(WING, induced_velocity_model=SIMPLE_WAKE)
    settled = flight(backend, WING)[0][0]
    first = flight(backend, spec, steps=1)[0][0]
    later = flight(backend, spec, steps=100)[0][0]
    assert first > 1.1 * settled  # the wake is not there yet: more lift
    assert abs(later / settled - 1.0) < 1e-3


def test_past_the_stall_the_wing_still_lifts_evenly(backend):
    lift, drag, roll, surfaces = flight(backend, dataclasses.replace(WING, induced_velocity_relaxation=0.7), alpha=math.radians(25.0), steps=20)
    assert np.isfinite(lift[0]) and lift[0] > 0.0 and drag[0] > 0.0 and abs(roll[0]) < 1e-6 * lift[0]


def test_environments_and_surfaces_do_not_mix(backend):
    xp = backend
    specs = [WING, dataclasses.replace(WING, induced_velocity_model=MOMENTUM, num_elements=5), dataclasses.replace(WING, num_elements=1),
             dataclasses.replace(WING, induced_velocity_model=SIMPLE_WAKE, num_elements=9)]
    speeds = np.array([8.0, 15.0, 22.0])
    surfaces = AeroSurfaces(specs, num_envs=3, backend=backend)
    forward, up = [math.cos(ALPHA), 0.0, math.sin(ALPHA)], [-math.sin(ALPHA), 0.0, math.cos(ALPHA)]
    many = lambda v: xp.array(np.broadcast_to(np.array(v, dtype=float), (3, 4, 3)).copy())
    flow = np.zeros((3, 4, 3))
    flow[..., 0] = -speeds[:, None]
    force, _ = surfaces.calculate(xp.array(flow), many(forward), many([0.0, 1.0, 0.0]), many(up), many([0.0, 0.0, 0.0]), 0.02)
    together = xp.to_numpy(force)
    for b, speed in enumerate(speeds):
        for k, spec in enumerate(specs):
            alone = AeroSurfaces([spec], backend=backend)
            one = lambda v: xp.array([[v]])
            f, _ = alone.calculate(one([-speed, 0.0, 0.0]), one(forward), one([0.0, 1.0, 0.0]), one(up), one([0.0, 0.0, 0.0]), 0.02)
            np.testing.assert_allclose(together[b, k], xp.to_numpy(f)[0, 0], rtol=1e-9, atol=1e-9)


def test_a_step_moves_what_the_surfaces_remember_on_by_one_step(backend):
    # The wake of a "simple wake" comes with exp(-t / 0.15 s): after one step of 0.02 s it is
    # 1 - exp(-0.02 / 0.15) of what it comes to, after two 1 - exp(-0.04 / 0.15).
    xp = backend
    surfaces = AeroSurfaces([dataclasses.replace(WING, induced_velocity_model=SIMPLE_WAKE)], backend=backend)
    one = lambda v: xp.array([[v]])
    forward, up = [math.cos(ALPHA), 0.0, math.sin(ALPHA)], [-math.sin(ALPHA), 0.0, math.cos(ALPHA)]
    wash = []
    for _ in range(400):
        surfaces.step(one([15.0, 0.0, 0.0]), one(forward), one([0.0, 1.0, 0.0]), one(up), one([0.0, 0.0, 0.0]), 0.02)
        wash.append(float(xp.to_numpy(surfaces.state["wake_induced"])[0, 0, 5, 1]))
    assert wash[-1] < -0.1
    np.testing.assert_allclose([wash[0] / wash[-1], wash[1] / wash[-1]], [1.0 - math.exp(-0.02 / 0.15), 1.0 - math.exp(-0.04 / 0.15)], rtol=1e-6)


def polar(backend, spec, degrees, speed=10.0):
    """CL and CD of a wing at each angle of attack."""
    xp, out = backend, []
    area, q = spec.chord * spec.span, 0.5 * 1.225 * speed**2
    for deg in degrees:
        a, one = math.radians(deg), lambda v: xp.array([[v]])
        surfaces = AeroSurfaces([spec], backend=backend)
        force, _ = surfaces.calculate(one([-speed, 0.0, 0.0]), one([math.cos(a), 0.0, math.sin(a)]), one([0.0, 1.0, 0.0]),
                                      one([-math.sin(a), 0.0, math.cos(a)]), one([0.0, 0.0, 0.0]), 0.02)
        force = xp.to_numpy(force)[0, 0]
        out.append((force[2] / (q * area), -force[0] / (q * area)))
    return np.array(out)


@pytest.mark.parametrize("elements, model", [(1, PRANDTL), (8, NONE), (8, PRANDTL), (8, SIMPLE_WAKE)])
@pytest.mark.parametrize("ar", [1.0, 6.0])
def test_broadside_to_the_flow_a_wing_is_a_flat_plate(backend, elements, model, ar):
    # Khan and Nahon: a normal force coefficient of 1.98, less for a short span (1.17 for a square plate).
    spec = SurfaceSpec(chord=0.3, span=0.3 * ar, num_elements=elements, induced_velocity_model=model)
    (cl, cd), = polar(backend, spec, [90.0])
    assert abs(cl) < 1e-6 and abs(cd / (1.98 * (1.0 - 0.41 * (1.0 - math.exp(-17.0 / ar)))) - 1.0) < 1e-3


@pytest.mark.parametrize("ar", [3.0, 6.0, 10.0])
def test_through_the_stall_the_lifting_line_goes_over_to_the_plate(backend, ar):
    spec = SurfaceSpec(chord=0.3, span=0.3 * ar, num_elements=8)
    line = polar(backend, spec, np.arange(0.0, 91.0, 1.0))
    piece = polar(backend, dataclasses.replace(spec, num_elements=1), np.arange(0.0, 91.0, 1.0))
    assert np.all(np.isfinite(line)) and np.all(line[:, 1] > 0.0)
    assert np.abs(np.diff(line[:, 0])).max() < 0.2  # no leaps from one degree to the next
    np.testing.assert_allclose(line[45:], piece[45:], atol=0.08)  # deep in the stall: the plate's coefficients
    assert line[:, 0].max() > piece[:, 0].max()  # the sections stall at their own angle, the downwash off


def test_no_speed_is_too_fast(backend):
    lift = [flight(backend, WING, speed=v, roll_rate=r)[0][0] for v, r in ((50.0, 0.0), (150.0, 0.0), (300.0, 0.0))]
    np.testing.assert_allclose([lift[1] / lift[0], lift[2] / lift[0]], [9.0, 36.0], rtol=1e-9)
    # A wing spinning about its length at 40 rad/s: the tips meet the air at 36 m/s.
    slow, fast = (flight(backend, dataclasses.replace(WING, induced_velocity_model=NONE), speed=0.5, roll_rate=r)[2][0] for r in (20.0, 40.0))
    assert fast < 1.5 * slow < 0.0
