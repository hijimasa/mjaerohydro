"""A surface in one piece that turns: each place along its span has its own flow."""

import math

import numpy as np

from mjaerohydro import AIR, PRANDTL, Surface
from mjaerohydro.aero import AeroSurfaces, uneven_share

CHORD, SPAN, SPEED, DENSITY = 0.3, 1.6, 12.0, 1.225
AR = SPAN / CHORD
WING_SLOPE = 2.0 * math.pi * AR / (AR + 2.0 * (AR + 4.0) / (AR + 2.0))


def wrench(flow, turning, **spec):
    spec = {"lift_slope": 2.0 * math.pi, **spec}
    surfaces = AeroSurfaces([Surface(chord=CHORD, span=SPAN, fluid_medium=AIR, **spec)], controller_density=0.0)
    v = lambda x: np.array(x, dtype=float).reshape(1, 1, 3)
    for _ in range(40):  # (the lifting line settles in a few)
        force, torque = surfaces.calculate(v(flow), v([1, 0, 0]), v([0, 1, 0]), v([0, 0, 1]), v([0, 0, 0]), 0.02, v(turning))
    return force[0, 0], torque[0, 0]


def test_a_wing_that_does_not_turn_has_the_forces_of_its_middle():
    for flow in ([-SPEED, 0.0, 1.0], [-3.0, 2.0, 4.0], [0.0, 0.0, -5.0]):
        force, torque = wrench(flow, [0.0, 0.0, 0.0])
        again, _ = wrench(flow, [0.0, 0.0, 0.0], num_elements=1)
        np.testing.assert_allclose(force, again)
        assert abs(torque[0]) < 1e-12 and abs(torque[2]) < 1e-12  # none about the chord or the normal


def test_a_wing_rolling_in_flight_is_held_as_the_lifting_line_holds_it():
    # Strips with the slope of the finite wing would hold it with 0.5 rho U c a p b^3 / 12 =
    # 1.60 N m; each half being in the other's upwash, the lifting line leaves 0.70 of that.
    rate = 0.5
    strips = 0.5 * DENSITY * SPEED * CHORD * WING_SLOPE * rate * SPAN ** 3 / 12.0
    share = uneven_share(SPAN, CHORD, 2.0 * math.pi, WING_SLOPE)
    assert abs(share - 0.699) < 0.002
    _, torque = wrench([-SPEED, 0.0, 0.0], [rate, 0.0, 0.0])
    assert abs(torque[0] / (-strips * share) - 1.0) < 0.01
    _, line = wrench([-SPEED, 0.0, 0.0], [rate, 0.0, 0.0], num_elements=24, induced_velocity_model=PRANDTL)
    assert abs(torque[0] / line[0] - 1.0) < 0.02
    _, other = wrench([-SPEED, 0.0, 0.0], [-rate, 0.0, 0.0])
    np.testing.assert_allclose(other[0], -torque[0])


def test_a_plate_spinning_about_its_chord_in_still_air_meets_the_drag_of_each_place():
    # Broadside everywhere, cd = 1.98 * (1 - 0.41 * (1 - exp(-17 / AR))): the torque is the sum of
    # 0.5 rho (w y)^2 c cd |y| over the span, rho c cd w^2 b^4 / 64.
    rate = 6.0
    cd = 1.98 * (1.0 - 0.41 * (1.0 - math.exp(-17.0 / AR)))
    force, torque = wrench([0.0, 0.0, 0.0], [rate, 0.0, 0.0])
    assert abs(torque[0] / (-DENSITY * CHORD * cd * rate * rate * SPAN ** 4 / 64.0) - 1.0) < 1e-9
    np.testing.assert_allclose(force, 0.0, atol=1e-12)


def test_a_wing_turning_about_its_normal_lifts_more_on_the_side_that_goes_faster():
    # Turning about the normal, the one half goes faster through the air than the other: its
    # lift is more by 2 U w y of U^2, which rolls the wing with 0.5 rho c cl 2 U w b^3 / 12.
    rate, zero = 0.5, -3.0
    cl = WING_SLOPE * math.radians(3.0)
    _, torque = wrench([-SPEED, 0.0, 0.0], [0.0, 0.0, rate], zero_lift_aoa=zero)
    assert abs(abs(torque[0]) / (0.5 * DENSITY * CHORD * cl * 2.0 * SPEED * rate * SPAN ** 3 / 12.0) - 1.0) < 0.01
    assert torque[0] < 0.0 and torque[2] < 0.0  # rolled towards the slow side, and held against the turning


def test_the_share_of_the_unevenness_goes_to_all_of_it_for_a_long_wing():
    shares = [uneven_share(ar * CHORD, CHORD, 2.0 * math.pi, 2.0 * math.pi * ar / (ar + 2.0 * (ar + 4.0) / (ar + 2.0))) for ar in (3, 6, 10, 20, 200)]
    assert shares == sorted(shares) and 0.65 < shares[0] < 0.68 and shares[-1] > 0.95
