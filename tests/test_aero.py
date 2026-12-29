"""The surfaces against numbers worked out by hand (those of the C++'s tests)."""
import dataclasses

import numpy as np

from mjaerohydro.aero import NONE, AeroSurfaces, SurfaceSpec

CAMBER = 0.5 * 3.141592653589793 * 4.0 / 57.29577951308232  # the camber's moment, nose down: pi/2 times the angle of no lift
WING = SurfaceSpec(chord=0.6, span=1.8, zero_lift_aoa=-4.0, stall_angle_high_air=20.0, stall_angle_low_air=-20.0,
                   skin_friction_air=0.015)


def level(backend, flow):
    xp = backend
    one = lambda v: xp.array([[v]])
    return one(flow), one([1.0, 0.0, 0.0]), one([0.0, 1.0, 0.0]), one([0.0, 0.0, 1.0]), one([0.0, 0.0, 0.0])


def test_coefficients_below_the_stall(backend):
    surfaces = AeroSurfaces([WING], backend=backend)
    cl, cd, cm = (float(backend.to_numpy(c)[0, 0]) for c in surfaces.coefficients(0.0))
    assert abs(cl - 0.226772) < 1e-6 and abs(cd - 0.025383) < 1e-6 and abs(cm + 0.018238 + CAMBER) < 1e-6
    cl, cd, cm = (float(backend.to_numpy(c)[0, 0]) for c in surfaces.coefficients(np.radians(5.0), True))
    assert abs(cl - 0.510238) < 1e-6 and abs(cd - (0.015 + 0.01 * np.radians(9.0) ** 2)) < 1e-9
    # A section's lift is at the quarter of the chord; its moment there is the camber's, pi/2 times the angle of no lift.
    assert abs(cm - 0.5 * np.pi * np.radians(-4.0)) < 1e-9
    again = float(backend.to_numpy(surfaces.coefficients(np.radians(-2.0), True)[2])[0, 0])
    assert abs(again - cm) < 1e-12  # whatever the angle


def test_a_wing_in_a_head_wind(backend):
    # 0.5 * 1.225 * 20^2 * 1.08 m2 = 264.6 N a unit of coefficient.
    surfaces = AeroSurfaces([WING], backend=backend)
    force, torque = (backend.to_numpy(x)[0, 0] for x in surfaces.calculate(*level(backend, [-20.0, 0.0, 0.0]), 0.02))
    np.testing.assert_allclose(force, [-264.6 * 0.025383, 0.0, 264.6 * 0.226772], atol=2e-4)
    np.testing.assert_allclose(torque, [0.0, 264.6 * 0.6 * (0.018238 + CAMBER), 0.0], atol=2e-4)


def test_elements_without_induced_velocities_are_the_wing_in_one_piece(backend):
    surfaces = AeroSurfaces([dataclasses.replace(WING, num_elements=8, induced_velocity_model=NONE)], backend=backend)
    force, torque = (backend.to_numpy(x)[0, 0] for x in surfaces.calculate(*level(backend, [-20.0, 0.0, 0.0]), 0.02))
    np.testing.assert_allclose(force, [-264.6 * 0.025383, 0.0, 264.6 * 0.226772], atol=2e-4)  # with the drag that comes of the lift
    np.testing.assert_allclose(torque, [0.0, 264.6 * 0.6 * (0.018238 + CAMBER), 0.0], atol=2e-4)


def test_many_environments_at_once(backend):
    # 4096 environments, each at its own speed: lift goes with the speed squared.
    n = 4096
    xp = backend
    surfaces = AeroSurfaces([WING, WING], num_envs=n, backend=backend)
    speed = np.linspace(5.0, 30.0, n)
    flow = np.zeros((n, 2, 3))
    flow[..., 0] = -speed[:, None]
    axis = lambda v: xp.array(np.broadcast_to(np.array(v, dtype=float), (n, 2, 3)).copy())
    force, _ = surfaces.calculate(xp.array(flow), axis([1, 0, 0]), axis([0, 1, 0]), axis([0, 0, 1]), axis([0, 0, 0]), 0.02)
    lift = xp.to_numpy(force)[..., 2]
    np.testing.assert_allclose(lift[:, 0], 0.5 * 1.225 * speed**2 * 1.08 * 0.226772, rtol=1e-5)
    np.testing.assert_allclose(lift[:, 0], lift[:, 1])
