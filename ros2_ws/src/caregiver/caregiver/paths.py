"""Where the project's files are, found from this file's location."""

import os
from pathlib import Path

# ros2_ws/src/caregiver/caregiver/paths.py -> project root. This works because
# `pixi run build` uses --symlink-install, so this file is the one in the source tree.
PROJECT = Path(__file__).resolve().parents[4]
MODELS = Path(os.environ.get("CAREGIVER_MODELS", PROJECT / "models"))
ALERTS = Path(os.environ.get("CAREGIVER_ALERTS", PROJECT / "alerts"))
