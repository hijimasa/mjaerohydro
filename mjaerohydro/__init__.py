"""Aerodynamic surfaces, buoyancy and the water's resistance for robots in MuJoCo, described
by the model's own sites, geoms and bodies, for many environments at once: on numpy, or on torch (a GPU's or the CPU's)."""
__version__ = "0.9.0"

from .aero import AIR, AUTO, MOMENTUM, NONE, PRANDTL, SIMPLE_WAKE, WATER  # noqa: F401
from .aero import SurfaceSpec as Surface  # noqa: F401
from .backend import NumpyBackend, TorchBackend  # noqa: F401
from .buoyancy import EXPLICIT, FROM_DENSITY, FROM_GEOMETRY  # noqa: F401
from .buoyancy import BuoyancySpec as Float  # noqa: F401
from .buoyancy import HydroParameters as Hydro  # noqa: F401
from .propeller import Propeller  # noqa: F401
from .robot import RobotFluids, Settings  # noqa: F401
from .water import Extent, Wave, Waves, sea  # noqa: F401
from .water import WaterSurface as Water  # noqa: F401
