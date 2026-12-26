"""Configuration and shared paths."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
N_NUMBERS, N_PICK = 37, 7
BASE_RATE = N_PICK / N_NUMBERS


def load_config(path=None, data=None, out=None):
    """Load YAML settings. `out` redirects results and models (for trial runs)."""
    cfg = yaml.safe_load(Path(path or ROOT / "configs/default.yaml").read_text("utf-8"))
    if data:
        cfg["data"]["path"] = str(data)
    if out:
        cfg["paths"] = {"results": str(Path(out) / "results"),
                        "models": str(Path(out) / "models")}
    cfg["data"]["path"] = ROOT / cfg["data"]["path"]
    cfg["paths"] = {k: ROOT / v for k, v in cfg["paths"].items()}
    for path in cfg["paths"].values():
        path.mkdir(parents=True, exist_ok=True)
    return cfg


def per_model(section, name):
    return section.get(name, section["default"])
