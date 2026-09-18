"""Sichuan smart-agriculture ABM + SD model."""

import re as _re
from pathlib import Path as _Path


def _config_version() -> str:
    # The model version lives in config/model_params.yaml. A hard-coded
    # constant here stayed at 0.4.8 through four releases and stamped every
    # Monte Carlo manifest with the wrong version, so it is read, not copied.
    path = _Path(__file__).resolve().parents[2] / "config" / "model_params.yaml"
    try:
        match = _re.search(r'^\s*version:\s*"?([0-9][0-9.]*)"?', path.read_text(encoding="utf-8"),
                           _re.MULTILINE)
    except OSError:
        return "unknown"
    return match.group(1) if match else "unknown"


__version__ = _config_version()
