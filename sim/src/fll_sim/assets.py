"""Asset path helpers for FLL BIOGLOW simulator."""

from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = SIM_ROOT / "assets"
BIOGLOW_DIR = ASSETS_DIR / "bioglow"
MAT_COLOR_PATH = BIOGLOW_DIR / "mat" / "bioglow_mat_color.png"
MAT_WIREFRAME_PATH = BIOGLOW_DIR / "mat" / "2026-bioglow-planner.jpeg"
ROBOTS_DIR = ASSETS_DIR / "robots"
ATTACHMENTS_DIR = ASSETS_DIR / "attachments"
MISSIONS_DIR = ASSETS_DIR / "missions"
