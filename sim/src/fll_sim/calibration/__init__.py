"""Phase 4: Real-Robot Calibration & Trajectory Telemetry for FLL BIOGLOW."""

from .benchmark import (
    CalibrationFitResult,
    CalibrationMeasurement,
    CalibrationReport,
    fit_robot_profile,
    run_sim_calibration_suite,
)
from .overlay import (
    TRAJECTORY_PALETTE,
    pixel_to_world,
    render_trajectory_overlay,
    world_to_pixel,
)

__all__ = [
    "CalibrationFitResult",
    "CalibrationMeasurement",
    "CalibrationReport",
    "TRAJECTORY_PALETTE",
    "fit_robot_profile",
    "pixel_to_world",
    "render_trajectory_overlay",
    "run_sim_calibration_suite",
    "world_to_pixel",
]
