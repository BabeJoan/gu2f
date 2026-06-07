from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict


DEFAULT_NOMAP_CONFIG = {
    "navigation": {
        "nav_ablation": "baseline",
    },
    "obstacle_avoidance": {
        "depth_gate": "footprint",
        "blocked_forward": "turn_retry",
    },
}


def default_nomap_config_path() -> str:
    return os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "config", "nomap_config.json")
    )


def nomap_config_path() -> str:
    return os.environ.get("NOMAP_CONFIG_FILE", default_nomap_config_path())


@lru_cache(maxsize=4)
def load_nomap_config(path: str = "") -> Dict[str, Any]:
    config_path = path or nomap_config_path()
    config = dict(DEFAULT_NOMAP_CONFIG)
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    except FileNotFoundError:
        return config
    except json.JSONDecodeError as exc:
        print(f"[WARN][NoMap][Config] failed to parse {config_path}: {exc}; using defaults")
        return config

    if not isinstance(loaded, dict):
        print(f"[WARN][NoMap][Config] {config_path} is not a JSON object; using defaults")
        return config

    return _merge_dicts(config, loaded)


def clear_nomap_config_cache() -> None:
    load_nomap_config.cache_clear()


def get_nomap_config_value(section: str, key: str, default: Any = None) -> Any:
    config = load_nomap_config()
    section_data = config.get(section, {})
    if not isinstance(section_data, dict):
        return default
    return section_data.get(key, default)


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for key, value in base.items():
        if isinstance(value, dict):
            merged[key] = dict(value)
        else:
            merged[key] = value

    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged
