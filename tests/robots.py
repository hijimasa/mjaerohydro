"""The two robots of tests/reference (boat.xml, glider.xml): what is a wing and what floats."""
import math

from mjaerohydro import AIR, NONE, PRANDTL, Float, Surface


def rpy(roll, pitch, yaw):
    """Rotations about the fixed axes x, y, z in that order, as a quaternion (w x y z)."""
    cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


ROBOTS = {
    "boat": dict(
        surfaces=[Surface(body="mast", origin_xyz=(0.0, 0.0, 0.1), origin_quat=rpy(1.5708, 0.0, 0.0), chord=0.2, span=0.4,
                          fluid_medium=AIR)],
        floats=[Float(body="base_link", density=0.4, hydrodynamic=True)]),
    "glider": dict(
        surfaces=[Surface(body="base_link", origin_xyz=(0.05, 0.0, 0.02), origin_quat=rpy(0.0, 0.05, 0.0), chord=0.3, span=1.6,
                          lift_slope=6.0, zero_lift_aoa=-3.0, fluid_medium=AIR, num_elements=6, induced_velocity_model=PRANDTL,
                          taper_ratio=0.7, enable_unsteady_effects=True),
                  Surface(body="tail", chord=0.15, span=0.5, lift_slope=6.0),
                  Surface(body="fin", origin_xyz=(-0.05, 0.0, 0.0), origin_quat=rpy(1.5708, 0.0, 0.0), chord=0.15, span=0.3,
                          lift_slope=6.0, fluid_medium=AIR, num_elements=4, induced_velocity_model=NONE)],
        floats=[]),
}
