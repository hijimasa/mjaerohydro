"""The water against numbers worked out by hand."""
import numpy as np

from mjaerohydro.buoyancy import BOX, BuoyancySpec, FloatingBodies, Shape


def test_a_box_half_under_carries_half_the_water_it_displaces(backend):
    # 100 kg at half the water's density displaces 0.2 m3: 1962 N all under.
    xp = backend
    bodies = FloatingBodies([BuoyancySpec(density=0.5, shape=Shape(BOX, (1.0, 1.0, 1.0)))], backend=backend)
    upright = xp.array(np.eye(3)[None, None])
    for z, share in ((0.0, 0.5), (-2.0, 1.0), (2.0, 0.0), (0.25, 0.25)):
        _, forces, submerged = bodies.compute(xp.array([100.0]), xp.array([[[0.0, 0.0, z]]]), upright, 0.0)
        assert abs(float(xp.to_numpy(submerged)[0, 0]) - share) < 1e-12
        np.testing.assert_allclose(xp.to_numpy(forces).sum(axis=2)[0, 0], [0.0, 0.0, 1962.0 * share], atol=1e-9)


def test_many_environments_at_once(backend):
    xp, n = backend, 2048
    bodies = FloatingBodies([BuoyancySpec(density=0.5, shape=Shape(BOX, (1.0, 1.0, 1.0)), hydrodynamic=True)], num_envs=n, backend=backend)
    z = np.linspace(-1.0, 1.0, n)
    position = np.zeros((n, 1, 3))
    position[..., 2] = z[:, None]
    R = xp.array(np.broadcast_to(np.eye(3), (n, 1, 3, 3)).copy())
    _, forces, submerged = bodies.compute(xp.array([100.0]), xp.array(position), R, 0.0)
    np.testing.assert_allclose(xp.to_numpy(submerged)[:, 0], np.clip(0.5 - z, 0.0, 1.0), atol=1e-12)
    # Sinking at 1 m/s, all under: suction pushes up, (10 + 10) * 0.25 m2 a voxel, eight of them.
    sinking = np.zeros((n, 1, 3))
    sinking[..., 2] = -1.0
    force, _ = bodies.hydrodynamics(xp.array([100.0]), xp.array(position), R, xp.array(position), xp.array(sinking), xp.zeros((n, 1, 3)), 0.0)
    np.testing.assert_allclose(xp.to_numpy(force)[0, 0], [0.0, 0.0, 40.0], atol=1e-9)
