"""Persistent user configuration (~/.local/share/b70/config.json)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .hardware import get_b70_home


DEFAULT_CONFIG: dict[str, Any] = {
    "model_dirs": [],
    "default_quality": "lossless",
    "default_profile": "single",
    "default_port": 8001,
    "ctxkeeper_budget": 24576,
    "ctxkeeper_recipe": "agent",
}


def config_path() -> Path:
    d = get_b70_home()
    d.mkdir(parents=True, exist_ok=True)
    return d / "config.json"


def load_config() -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg["model_dirs"] = list(DEFAULT_CONFIG["model_dirs"])
    p = config_path()
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
                if not isinstance(cfg.get("model_dirs"), list):
                    cfg["model_dirs"] = []
        except Exception:
            pass
    return cfg


def save_config(cfg: dict[str, Any]) -> Path:
    p = config_path()
    p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return p


def add_model_dir(path: str | Path) -> dict[str, Any]:
    cfg = load_config()
    resolved = str(Path(path).expanduser().resolve())
    dirs = list(cfg.get("model_dirs") or [])
    if resolved not in dirs:
        dirs.append(resolved)
    cfg["model_dirs"] = dirs
    save_config(cfg)
    return cfg


def remove_model_dir(path: str | Path) -> dict[str, Any]:
    cfg = load_config()
    target = str(Path(path).expanduser().resolve())
    raw_target = str(path)
    cfg["model_dirs"] = [d for d in (cfg.get("model_dirs") or []) if d != target and d != raw_target]
    save_config(cfg)
    return cfg
