"""The added mass of a wing in elements: the fluid a thin plate takes along when it speeds up
square to itself, rho pi (c/2)^2 a metre of span. What it adds is found as the difference
between the same flight with it and without."""
import dataclasses
import math

import numpy as np
import pytest

from mjaerohydro.aero import NONE, WATER, AeroSurfaces, SurfaceSpec

WING = SurfaceSpec(chord=0.3, span=1.2, num_elements=6, induced_velocity_model=NONE, enable_unsteady_effects=True, enable_wagner_lag=False)
MASS = 1.225 * math.pi * 0.15**2 * 1.2  # [kg] of air
DT = 0.02


def rotation(pitch, roll):
    cp, sp, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    nose_up = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
    rolled = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rolled @ nose_up  # columns: forward, left, up


def added(backend, flow_at, turning_at=lambda t: np.zeros(3), frame=np.eye(3), relative=(0.0, 0.0, 0.0), steps=5, spec=WING, body_mass=None):
    """What the added mass adds, step by step: (steps, 3) force and torque."""
    xp, out = backend, []
    one = lambda v: xp.array(np.array(v, dtype=float).reshape(1, 1, 3))
    pair = [AeroSurfaces([dataclasses.replace(spec, enable_added_mass=on)], backend=backend, body_mass=body_mass) for on in (True, False)]
    for k in range(steps):
        t = k * DT
        got = [s.calculate(one(flow_at(t)), one(frame[:, 0]), one(frame[:, 1]), one(frame[:, 2]), one(relative), DT, one(turning_at(t))) for s in pair]
        out.append([xp.to_numpy(got[0][i] - got[1][i])[0, 0] for i in (0, 1)])
    return np.array(out)[:, 0], np.array(out)[:, 1]


@pytest.mark.parametrize("pitch, roll", [(0.0, 0.0), (0.5, 0.0), (0.3, -0.7)])
def test_a_wing_speeding_up_along_its_normal_is_held_back_by_the_air_it_takes_along(backend, pitch, roll):
    frame = rotation(pitch, roll)
    forward, up = frame[:, 0], frame[:, 2]
    # The wing goes ahead at 8 m/s and up along its normal at 3 m/s2: the air comes the other way.
    force, torque = added(backend, lambda t: -8.0 * forward - 3.0 * t * up, frame=frame, relative=(0.4, 0.2, -0.1))
    np.testing.assert_allclose(force[0], 0.0, atol=1e-12)  # nothing to tell a change by yet
    np.testing.assert_allclose(force[1:], np.tile(-MASS * 3.0 * up, (4, 1)), rtol=1e-9, atol=1e-12)
    # At the middle of the chord, a quarter of it behind the surface's origin.
    np.testing.assert_allclose(torque[1:], np.tile(np.cross(np.array([0.4, 0.2, -0.1]) - 0.075 * forward, -MASS * 3.0 * up), (4, 1)), rtol=1e-9, atol=1e-12)


def test_speeding_up_along_the_chord_or_the_span_takes_no_air_along(backend):
    for along in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
        force, torque = added(backend, lambda t: np.array([-8.0, 0.0, 1.0]) - 3.0 * t * np.array(along))
        np.testing.assert_allclose(force, 0.0, atol=1e-12)
        np.testing.assert_allclose(torque, 0.0, atol=1e-12)


def test_pitching_faster_and_faster_moves_the_middle_of_the_chord(backend):
    # Nose down at 2 rad/s2 (about the span, to the left): the middle of the chord, 0.075 m
    # behind, speeds up upwards at 0.15 m/s2. (In still air: in a flow along the chord the
    # turning itself changes the flow along the normal, which is not this force but the one of
    # test_pitching_surface.py.)
    force, _ = added(backend, lambda t: np.array([0.0, 0.0, 0.0]), lambda t: np.array([0.0, 2.0 * t, 0.0]))
    np.testing.assert_allclose(force[1:], np.tile([0.0, 0.0, -MASS * 0.15], (4, 1)), rtol=1e-9, atol=1e-12)


def test_a_wing_pitching_evenly_in_flight_takes_no_air_along(backend):
    # The flow along the normal changes as the wing turns in the flow along its chord, but
    # nothing speeds up: what holds the wing then is the force of the rate, and no added mass.
    rate = 0.4

    def frame_at(t):
        c, s = math.cos(rate * t), math.sin(rate * t)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # turned nose down, about y

    xp = backend
    one = lambda v: xp.array(np.array(v, dtype=float).reshape(1, 1, 3))
    pair = [AeroSurfaces([dataclasses.replace(WING, enable_added_mass=on)], backend=backend) for on in (True, False)]
    for k in range(6):
        frame = frame_at(k * DT)
        got = [s.calculate(one([-8.0, 0.0, 0.0]), one(frame[:, 0]), one(frame[:, 1]), one(frame[:, 2]), one([0.0, 0.0, 0.0]), DT,
                           one([0.0, rate, 0.0])) for s in pair]
        apart = xp.to_numpy(got[0][0] - got[1][0])[0, 0]
        assert np.abs(apart).max() < 0.02 * MASS * rate * 8.0  # (but for the step's own length)


def test_a_gust_pushes_as_a_wing_speeding_up_the_other_way(backend):
    force, _ = added(backend, lambda t: np.array([-8.0, 0.0, 3.0 * t]))  # the air speeding up upwards
    np.testing.assert_allclose(force[1:], np.tile([0.0, 0.0, MASS * 3.0], (4, 1)), rtol=1e-9, atol=1e-12)


def test_on_a_light_body_the_force_is_that_of_the_two_moving_as_one(backend):
    # In water the plate takes 1027 / 1.225 times as much along: 87 kg. A body of 2 kg that a
    # force would speed up at 3 m/s2 with that much held against it: the force comes, step by
    # step, to that of body and water together, m / (M + m) of what pushes.
    spec = dataclasses.replace(WING, fluid_medium=WATER)
    carried, body = MASS * 1027.0 / 1.225, 2.0
    pushed = 30.0
    speed, held, forces = 0.0, 0.0, []
    xp = backend
    one = lambda v: xp.array(np.array(v, dtype=float).reshape(1, 1, 3))
    pair = [AeroSurfaces([dataclasses.replace(spec, enable_added_mass=on)], controller_density=0.0, backend=backend, body_mass=[body])
            for on in (True, False)]
    for _ in range(12):
        flow = [-8.0, 0.0, -speed]
        got = [float(xp.to_numpy(s.calculate(one(flow), one([1, 0, 0]), one([0, 1, 0]), one([0, 0, 1]), one([0, 0, 0]), DT)[0])[0, 0, 2]) for s in pair]
        held = got[0] - got[1]
        forces.append(held)
        speed += (pushed + held) / body * DT  # (the other forces of the water left out: they are in both)
    assert abs(forces[-1] / (-pushed * carried / (body + carried)) - 1.0) < 1e-6
    assert all(abs(f) <= pushed for f in forces)  # and never more than what pushes
