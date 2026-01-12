"""
policy.py

tiny rule-based navigation policy

input:
    - direction label (normalized)
    - mutable state dict
output:
    - action in {turn_left, turn_right, move_forward, look_up, look_down, stop, idle}
"""

from __future__ import annotations
from typing import Dict, Optional


from .session_types import Action, DirectionLabel


# here is the main contribution
def init_nav_state() -> Dict[str, Optional[DirectionLabel]]:
    """
    initializes a navigation state dict.

    fields:
        - last_dir: last non "not_visible" direction label observed.
        - visible_streak: how many consecutive steps the target has been visible.
        - steps_since_last_visible: how many steps since the target was last visible.
        - turn_side: preferred turn direction when not visible.
    """
    return {
        "last_dir": None,
        "visible_streak": 0,
        "steps_since_last_visible": 0,
        "turn_side": "left",
    }


def policy_step(direction: DirectionLabel, state: Dict[str, str | int | None],) -> Action:
    """
    VLM-guided policy (current): 
        - if visible: stop immediately
        - if not visible: follow last or current VLM direction guess; otherwise sweep
    """

    last_dir = state["last_dir"]
    visible_streak = int(state.get("visible_streak") or 0)
    steps_since_last_visible = int(state.get("steps_since_last_visible") or 0)
    turn_side = (state.get("turn_side") or "left") 

    if direction == "not-visible":
        steps_since_last_visible += 1
        visible_streak = 0

        if last_dir in {"front", "front_left", "front_right"}:
            action = "move_forward"
        elif last_dir == "left" or last_dir == "front_left":
            action = "turn_left"
        elif last_dir == "right" or last_dir == "front_right":
            action = "turn_right"
        else:
            action = "turn_left" if turn_side == "left" else "turn_right"

        if steps_since_last_visible > 10:
            turn_side = "right" if turn_side == "left" else "left"
            steps_since_last_visible = 0

    elif direction in {"front", "front_left", "front_right", "left", "right"}:
        steps_since_last_visible += 1
        visible_streak = 0
        last_dir = direction

        if direction in {"front", "front_left", "front_right"}:
            action = "move_forward"
        elif direction == "left" or direction == "front_left":
            action = "turn_left"
        elif direction == "right" or direction == "front_right":
            action = "turn_right"

    else:
        steps_since_last_visible = 0
        last_dir = direction
        visible_streak += 1
        action = "stop"

    state["last_dir"] = last_dir
    state["visible_streak"] = visible_streak
    state["steps_since_last_visible"] = steps_since_last_visible
    state["turn_side"] = turn_side

    return action


def policy_step_original(direction: DirectionLabel, state: Dict[str, str | int | None],) -> Action:
    """
    Original rule-based policy (for comparison):
        - not visible: vertical scan (look up/down), occasional horizontal turn
        - visible front: move forward up to a short streak then stop
        - visible side/behind: turn to align
    """

    last_dir = state["last_dir"]
    visible_streak = int(state.get("visible_streak") or 0)
    steps_since_last_visible = int(state.get("steps_since_last_visible") or 0)
    turn_side = (state.get("turn_side") or "left") 

    if direction == "not-visible":
        steps_since_last_visible += 1
        visible_streak = 0

        if steps_since_last_visible % 2 == 0:
            action: Action = "look_up"
        elif steps_since_last_visible % 2 == 1:
            action = "look_down"
        else:
            action = "turn_left" if turn_side == "left" else "turn_right"

        if steps_since_last_visible > 10:
            turn_side = "right" if turn_side == "left" else "left"
            steps_since_last_visible = 0

    else:
        steps_since_last_visible = 0
        last_dir = direction

        if direction in {"front_left", "front", "front_right"}:
            visible_streak += 1
            if visible_streak <= 3:
                action = "move_forward"
            else:
                action = "stop"
        elif direction == "left":
            action = "turn_left"
            visible_streak = 0
        elif direction == "right":
            action = "turn_right"
            visible_streak = 0
        elif direction == "behind":
            action = "turn_left"
            visible_streak = 0
        else:
            action = "idle"
        
        

    state["last_dir"] = last_dir
    state["visible_streak"] = visible_streak
    state["steps_since_last_visible"] = steps_since_last_visible
    state["turn_side"] = turn_side

    return action

    