"""Configuration loading and the defect / loss catalogue."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class DefectType:
    key: str
    label: str
    loss_fraction: float
    modules_affected: int
    severity_weight: float
    color: tuple

    def kw_lost(self, module_wp: float) -> float:
        return self.loss_fraction * self.modules_affected * module_wp / 1000.0


def hex_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def deep_update(base: dict, new: dict) -> dict:
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(open(DEFAULT_CONFIG, encoding="utf-8"))
    if path and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        deep_update(cfg, yaml.safe_load(open(path, encoding="utf-8")) or {})
    deep_update(cfg, overrides or {})
    cfg["defect_types"] = {
        k: DefectType(k, v[0], float(v[1]), int(v[2]), float(v[3]), hex_rgb(v[4])) for k, v in cfg["defects"].items()}
    for k, v in cfg["models"].items():
        p = Path(v)
        cfg["models"][k] = str(p if p.is_absolute() else ROOT / p)
    return cfg
