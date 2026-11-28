"""General-purpose 3D Granular Physics & Soil Mechanics (RFT) simulator for MuJoCo."""

from .controllers import (
    VALID_CTRL_MODES,
    make_control_callback,
    make_sinusoidal_callback,
    resolve_actuator_indices,
    rpm_to_rad_s,
)
from .discretizer import PatchSet, SurfaceDiscretizer
from .granular_engine import GranularEngine
from .inspector import format_inspection_report, inspect_model
from .media import GranularMedium
from .rft_model import GranularRFTModel
from .runner import (
    SimulationConfig,
    SimulationLogger,
    plot_simulation_summary,
    resolve_tracked_body,
    run_simulation,
)

__all__ = [
    "GranularEngine",
    "GranularMedium",
    "GranularRFTModel",
    "PatchSet",
    "SimulationConfig",
    "SimulationLogger",
    "SurfaceDiscretizer",
    "VALID_CTRL_MODES",
    "format_inspection_report",
    "inspect_model",
    "make_control_callback",
    "make_sinusoidal_callback",
    "plot_simulation_summary",
    "resolve_actuator_indices",
    "resolve_tracked_body",
    "run_simulation",
    "rpm_to_rad_s",
]
