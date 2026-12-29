"""The water against numbers worked out by hand."""
import numpy as np

from mjaerohydro.buoyancy import BOX, BuoyancySpec, FloatingBodies, Shape


def test_a_box_half_under_carries_half_the_water_it_displaces(backend):
    # 100 kg at half the water's density displaces 0.2 m3: 1962 N all under.
    xp = backend
    bodies = FloatingBodies([BuoyancySpec(density=0.5, shape=Shape(BOX, (1.0, 1.0, 1.0)))], backend=backend)
    upright = xp.array(np.eye(3)[None, None])
    for z, share in ((0.0, 0.5), (-2.0, 1.0), (2.0, 0.0), (0.25, 0.25)):
        force, torque, submerged = bodies.buoyancy(xp.array([100.0]), xp.array([[[0.0, 0.0, z]]]), upright, 0.0)
        assert abs(float(xp.to_numpy(submerged)[0, 0]) - share) < 1e-12
        np.testing.assert_allclose(xp.to_numpy(force)[0, 0], [0.0, 0.0, 1962.0 * share], atol=1e-9)
        np.testing.assert_allclose(xp.to_numpy(torque)[0, 0], [0.0, 0.0, 0.0], atol=1e-9)


def test_many_environments_at_once(backend):
    xp, n = backend, 2048
    bodies = FloatingBodies([BuoyancySpec(density=0.5, shape=Shape(BOX, (1.0, 1.0, 1.0)), hydrodynamic=True)], num_envs=n, backend=backend)
    z = np.linspace(-1.0, 1.0, n)
    position = np.zeros((n, 1, 3))
    position[..., 2] = z[:, None]
    R = xp.array(np.broadcast_to(np.eye(3), (n, 1, 3, 3)).copy())
    _, _, submerged = bodies.buoyancy(xp.array([100.0]), xp.array(position), R, 0.0)
    np.testing.assert_allclose(xp.to_numpy(submerged)[:, 0], np.clip(0.5 - z, 0.0, 1.0), atol=1e-12)
    # Along x at 1 m/s, all under: friction on the four faces along the motion, 4 m2, by the
    # ITTC line at a Reynolds number of 1e6 (0.075 / 16).
    along = np.zeros((n, 1, 3))
    along[..., 0] = 1.0
    force, _ = bodies.friction(xp.array(position), R, xp.array(position), xp.array(along), xp.zeros((n, 1, 3)), 0.0)
    np.testing.assert_allclose(xp.to_numpy(force)[0, 0], [-0.5 * 1000 * 4.0 * 0.075 / 16, 0.0, 0.0], atol=1e-9)
    # Half under: half of that.
    np.testing.assert_allclose(xp.to_numpy(force)[n // 2, 0, 0], -0.5 * 1000 * 4.0 * 0.075 / 16 * (0.5 - z[n // 2]), atol=1e-9)
