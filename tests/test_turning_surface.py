"""A surface in one piece that turns: each place along its span has its own flow."""

import math

import numpy as np

from mjaerohydro import AIR, NONE, PRANDTL, Surface
from mjaerohydro.aero import SPAN_SHARES, AeroSurfaces, span_loading, uneven_share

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
    # Turning about the normal, the one half goes faster through the air than the other and
    # lifts more, which rolls the wing. Strips that know nothing of each other would roll it
    # with 0.5 rho c cl 2 U w b^3 / 12; the lifting line with less - the lift is less towards
    # the tips, and what one half lifts more the other evens out in part - and so does the
    # wing in one piece.
    rate = 0.5
    for zero, pitch in ((-3.0, 0.0), (0.0, 4.0), (-3.0, 3.0)):  # lifting by its camber, by its angle, by both
        flow = [-SPEED * math.cos(math.radians(pitch)), 0.0, SPEED * math.sin(math.radians(pitch))]
        strips = 0.5 * DENSITY * CHORD * WING_SLOPE * math.radians(pitch - zero) * 2.0 * SPEED * rate * SPAN ** 3 / 12.0
        _, torque = wrench(flow, [0.0, 0.0, rate], zero_lift_aoa=zero)
        _, line = wrench(flow, [0.0, 0.0, rate], zero_lift_aoa=zero, num_elements=48, induced_velocity_model=PRANDTL)
        assert abs(torque[0] / line[0] - 1.0) < 0.02
        assert 0.4 < -torque[0] / strips < 0.8
        assert torque[0] < 0.0 and torque[2] < 0.0  # rolled towards the slow side, and held against the turning


def test_the_lift_is_spread_along_the_span_as_the_lifting_line_spreads_it():
    loading = span_loading(SPAN, CHORD, 2.0 * math.pi)
    np.testing.assert_allclose(loading, [0.736, 1.076, 1.142] * 2, atol=0.002)  # from the tip to the middle, each half
    assert abs(float(np.sum(loading * np.array(SPAN_SHARES))) - 1.0) < 1e-12  # the wing's lift is what it was
    long = span_loading(200.0 * CHORD, CHORD, 2.0 * math.pi)
    assert long.min() > 0.93  # (a long wing: nearly even)


def test_the_share_of_the_unevenness_goes_to_all_of_it_for_a_long_wing():
    shares = [uneven_share(ar * CHORD, CHORD, 2.0 * math.pi, 2.0 * math.pi * ar / (ar + 2.0 * (ar + 4.0) / (ar + 2.0))) for ar in (3, 6, 10, 20, 200)]
    assert shares == sorted(shares) and 0.65 < shares[0] < 0.68 and shares[-1] > 0.95


def test_elements_without_induced_velocities_are_the_same_finite_wing():
    # In level flight, rolling, turning, pitching, stalled and spinning broadside: what a wing
    # in one piece has, but for how finely the span is cut.
    kinds = {"zero_lift_aoa": -2.0}
    for pitch, turning in ((5.0, [0, 0, 0]), (3.0, [0.5, 0, 0]), (3.0, [0, 0, 0.5]), (3.0, [0, 0.5, 0]), (30.0, [0.5, 0, 0]), (90.0, [3.0, 1.0, 0])):
        flow = [-SPEED * math.cos(math.radians(pitch)), 0.0, SPEED * math.sin(math.radians(pitch))]
        whole = np.concatenate(wrench(flow, turning, **kinds))
        cut = np.concatenate(wrench(flow, turning, num_elements=24, induced_velocity_model=NONE, **kinds))
        np.testing.assert_allclose(cut, whole, rtol=0.02, atol=0.005)


def test_the_spread_of_the_lift_over_the_elements_keeps_the_wings_lift():
    from mjaerohydro.aero import elements_of_a_finite_wing  # noqa

    n = 12
    y = (np.arange(n) + 0.5) * SPAN / n - 0.5 * SPAN
    width = np.full(n, SPAN / n)
    for taper in (1.0, 0.5):
        chord = CHORD * (1.0 - (1.0 - taper) * np.abs(2.0 * y / SPAN))
        loading, share, _ = elements_of_a_finite_wing(y, width, chord, np.zeros(n), SPAN, 2.0 * math.pi, WING_SLOPE)
        assert abs(float(np.sum(loading * chord * width) / np.sum(chord * width)) - 1.0) < 1e-12
        assert 0.6 < share < 1.0
        # A wing of one chord is loaded less towards its tips; one that narrows to half has,
        # for its chord there, more to carry outboard (which is why such wings stall there first).
        assert loading[0] < loading[n // 2] if taper == 1.0 else loading[1] > loading[n // 2]


def lift_of(**spec):
    flow = [-SPEED * math.cos(math.radians(2.0)), 0.0, SPEED * math.sin(math.radians(2.0))]
    return wrench(flow, [0.0, 0.0, 0.0], num_elements=24, **spec)[0][2]


def test_a_twisted_or_narrowing_wing_lifts_as_on_the_lifting_line():
    # The plate's slope of the finite wing is 3 % under the lifting line's at this aspect ratio:
    # with twist, and with a chord that narrows to half, by the same 3 %.
    for taper in (1.0, 0.5):
        level = lift_of(induced_velocity_model=NONE, taper_ratio=taper) / lift_of(induced_velocity_model=PRANDTL, taper_ratio=taper)
        assert 0.95 < level < 0.99
        for root, tip in ((0.0, -4.0), (3.0, -3.0), (2.0, 2.0)):
            kw = dict(taper_ratio=taper, twist_root=root, twist_tip=tip)
            ratio = lift_of(induced_velocity_model=NONE, **kw) / lift_of(induced_velocity_model=PRANDTL, **kw)
            assert abs(ratio / level - 1.0) < 0.01


def test_of_washout_less_is_felt_at_the_tips_and_some_in_the_middle():
    from mjaerohydro.aero import elements_of_a_finite_wing

    n = 24
    y = (np.arange(n) + 0.5) * SPAN / n - 0.5 * SPAN
    width, chord = np.full(n, SPAN / n), np.full(n, CHORD)
    even = elements_of_a_finite_wing(y, width, chord, np.full(n, 0.05), SPAN, 2.0 * math.pi, WING_SLOPE)[2]
    np.testing.assert_allclose(even, 0.05, rtol=1e-9)  # the same twist all along is an angle of attack
    washout = -0.07 * np.abs(2.0 * y / SPAN)
    felt = elements_of_a_finite_wing(y, width, chord, washout, SPAN, 2.0 * math.pi, WING_SLOPE)[2]
    assert washout[0] < felt[0] < 0.0 and felt[n // 2] < washout[n // 2] < 0.0


def test_the_aspect_ratio_of_a_wing_that_narrows_is_that_of_its_area():
    from mjaerohydro import MOMENTUM

    assert abs(Surface(chord=0.3, span=1.6, num_elements=8, taper_ratio=0.5).effective_aspect_ratio() - 1.6 / 0.225) < 1e-12
    assert abs(Surface(chord=0.3, span=1.6, taper_ratio=0.5).effective_aspect_ratio() - 1.6 / 0.3) < 1e-12  # in one piece: no taper
    assert abs(Surface(chord=0.3, span=1.6, num_elements=8, taper_ratio=0.5, induced_velocity_model=MOMENTUM).effective_aspect_ratio() - 1.6 / 0.3) < 1e-12
    assert Surface(chord=0.3, span=1.6, num_elements=8, taper_ratio=0.5, auto_aspect_ratio=False, aspect_ratio=4.0).effective_aspect_ratio() == 4.0
