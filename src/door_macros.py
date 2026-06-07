from __future__ import annotations

from typing import Dict, List, Optional

VALID_MACRO_ACTIONS = {"move_forward", "turn_left", "turn_right"}


def normalize_door_bearing(bearing: str) -> str:
    text = str(bearing or "front").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "center": "front",
        "ahead": "front",
        "straight": "front",
        "forward": "front",
        "front_center": "front",
        "left_side": "left",
        "right_side": "right",
        "slight_left": "front_left",
        "slight_right": "front_right",
    }
    return aliases.get(text, text)


def build_door_align_sequence(bearing: str) -> List[str]:
    """Turn-in-place sequence to face an estimated doorway bearing."""
    bearing = normalize_door_bearing(bearing)
    mapping = {
        "left": ["turn_left"] * 3,
        "front_left": ["turn_left"] * 2,
        "front": [],
        "front_right": ["turn_right"] * 2,
        "right": ["turn_right"] * 3,
    }
    return mapping.get(bearing, ["turn_right"])


def build_cross_door_forward_sequence(forward_steps: int = 8) -> List[str]:
    return ["move_forward"] * max(1, int(forward_steps))


def build_cross_door_macro(bearing: str, forward_steps: int = 8) -> List[Dict[str, str]]:
  align = build_door_align_sequence(bearing)
  forward = build_cross_door_forward_sequence(forward_steps)
  actions = align + forward
  return [{"action": action} for action in actions if action in VALID_MACRO_ACTIONS]


def action_dicts_from_strings(actions: List[str]) -> List[Dict[str, str]]:
    return [{"action": action} for action in actions if action in VALID_MACRO_ACTIONS]
