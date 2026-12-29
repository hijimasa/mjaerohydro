"""A surface that turns about its span: what holds it."""

import math

import numpy as np
import pytest

from mjaerohydro import AIR, NONE, PRANDTL, Surface
from mjaerohydro.aero import AeroSurfaces

CHORD, SPAN, SPEED, DENSITY = 0.3, 1.6, 12.0, 1.225
AR = SPAN / CHORD
WING_SLOPE = 2.0 * math.pi * AR / (AR + 2.0 * (AR + 4.0) / (AR + 2.0))
KINDS = {"one piece": {}, "elements": {"num_elements": 8, "induced_velocity_model": NONE},
         "lifting line": {"num_elements": 24, "induced_velocity_model": PRANDTL}}


def wrench(flow, turning, **spec):
    surfaces = AeroSurfaces([Surface(chord=CHORD, span=SPAN, fluid_medium=AIR, lift_slope=2.0 * math.pi, **spec)], controller_density=0.0)
    v = lambda x: np.array(x, dtype=float).reshape(1, 1, 3)
    for _ in range(40):  # (the lifting line settles in a few)
        force, torque = surfaces.calculate(v(flow), v([1, 0, 0]), v([0, 1, 0]), v([0, 0, 1]), v([0, 0, 0]), 0.02, v(turning))
    return force[0, 0], torque[0, 0]


@pytest.mark.parametrize("kind", ["one piece", "elements"])
def test_a_wing_pitching_in_flight_has_the_lift_of_the_flow_at_three_quarters_of_its_chord(kind):
    # Nose down at 0.5 rad/s, the wing meets at three quarters of its chord a flow that comes
    # 0.15 * 0.5 m/s more from above: 1.13 N less lift with the slope of the wing. And the
    # air that the turning plate turns with it pushes with rho pi (c/2)^2 U rate, 0.83 N.
    rate = 0.5
    lift = 0.5 * DENSITY * SPEED ** 2 * CHORD * SPAN * WING_SLOPE * (0.5 * CHORD * rate / SPEED)
    pushed = DENSITY * math.pi * CHORD ** 2 / 4.0 * SPAN * rate * SPEED
    force, torque = wrench([-SPEED, 0.0, 0.0], [0.0, rate, 0.0], **KINDS[kind])
    assert abs(force[2] / -(lift + pushed) - 1.0) < 0.01
    # About the quarter of the chord that push alone is the pi/8 rho U c^3 rate of the books;
    # the plate's lift, a little behind the quarter of the chord, adds to it.
    assert torque[1] < -math.pi / 8.0 * DENSITY * SPEED * CHORD ** 3 * rate * SPAN
    up, back = wrench([-SPEED, 0.0, 0.0], [0.0, -rate, 0.0], **KINDS[kind])
    np.testing.assert_allclose([up[2], back[1]], [-force[2], -torque[1]], rtol=1e-9)  # nose up: the other way


def test_on_the_lifting_line_the_downwash_takes_its_part_of_that_lift():
    rate = 0.5
    pushed = DENSITY * math.pi * CHORD ** 2 / 4.0 * SPAN * rate * SPEED
    force, torque = wrench([-SPEED, 0.0, 0.0], [0.0, rate, 0.0], **KINDS["lifting line"])
    # (A section's lift is at the quarter of its chord: the torque there is the push's alone.)
    assert abs(torque[1] / (-math.pi / 8.0 * DENSITY * SPEED * CHORD ** 3 * rate * SPAN) - 1.0) < 0.01
    still, _ = wrench([-SPEED, 0.0, -0.5 * CHORD * rate], [0.0, 0.0, 0.0], **KINDS["lifting line"])
    assert abs((force[2] + pushed) / still[2] - 1.0) < 0.01  # as a wing in that flow, not turning


@pytest.mark.parametrize("kind", ["one piece", "elements"])
def test_a_plate_spinning_about_its_span_in_still_air_meets_the_drag_of_each_place(kind):
    # About its origin, a quarter of the chord behind the leading edge: s behind it the plate
    # moves at s * rate, from -c/4 to 3c/4, against 0.5 rho cd w |w|.
    rate = 6.0
    cd = 1.98 * (1.0 - 0.41 * (1.0 - math.exp(-17.0 / AR)))
    size = 0.5 * DENSITY * cd * SPAN * rate * rate
    force, torque = wrench([0.0, 0.0, 0.0], [0.0, rate, 0.0], **KINDS[kind])
    assert abs(force[2] / (-size * ((0.75 * CHORD) ** 3 - (0.25 * CHORD) ** 3) / 3.0) - 1.0) < 0.005
    assert abs(torque[1] / (-size * ((0.75 * CHORD) ** 4 + (0.25 * CHORD) ** 4) / 4.0) - 1.0) < 0.005


@pytest.mark.parametrize("kind", ["one piece", "elements"])
def test_a_plate_broadside_to_the_flow_is_held_against_turning(kind):
    # Broadside at 4 m/s and turning at 0.3 rad/s: about the middle of the chord the drag of
    # each place makes rho cd |w| rate c^3 / 12 a metre of span; and the middle itself, a
    # quarter of the chord behind the origin, meets 0.0225 m/s more.
    w, rate = 4.0, 0.3
    cd = 1.98 * (1.0 - 0.41 * (1.0 - math.exp(-17.0 / AR)))
    _, still = wrench([0.0, 0.0, -w], [0.0, 0.0, 0.0], **KINDS[kind])
    _, turning = wrench([0.0, 0.0, -w], [0.0, rate, 0.0], **KINDS[kind])
    about_middle = DENSITY * cd * w * rate * CHORD ** 3 / 12.0 * SPAN
    more = DENSITY * cd * CHORD * SPAN * w * (0.25 * CHORD * rate) * 0.25 * CHORD
    assert abs((turning[1] - still[1]) / -(about_middle + more) - 1.0) < 0.02
