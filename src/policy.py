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
    decide next action based on direction label and update state.

    simple heuristic:
        - if not visible: 
            - keep turning in the preferred direction to search.
            - occasionally look_up / look_down to scan vertically.
        - if visible:
            - front: move forward once then stop after a short streak.
            - left/right: turn towards the target.
            - behind: turn in preferred direction.
    """

    last_dir = state["last_dir"]
    visible_streak = int(state.get("visible_streak") or 0)
    steps_since_last_visible = int(state.get("steps_since_last_visible") or 0)
    turn_side = (state.get("turn_side") or "left") 


    # -------------- not visible: search mode --------------
    if direction == "not-visible":
        steps_since_last_visible += 1
        visible_streak = 0


        # occasionally search vertically
        if steps_since_last_visible % 2 == 0:
            action: Action = "look_up"
        elif steps_since_last_visible % 2 == 1:
            action = "look_down"
        else:
            # horizontal search
            action = "turn_left" if turn_side == "left" else "turn_right"

        # after a while, flip search direction to avoid spinning forever
        if steps_since_last_visible > 10:
            turn_side = "right" if turn_side == "left" else "left"
            steps_since_last_visible = 0  # reset

        action: Action = "turn_left" if turn_side == "left" else "turn_right"


    # -------------- visible: align and approach --------------
    else:
        steps_since_last_visible = 0
        last_dir = direction
        visible_streak += 1

        if direction == "front":
            # if we consistently see the object in front, stop
            if visible_streak >= 2:
                action = "stop"
            else:
                action = "move_forward"
        elif direction in ("front-left", "left"):
            action = "turn_left"
            visible_streak = 0  # we are still adjusting
        elif direction in ("front-right", "right"):
            action = "turn_right"
            visible_streak = 0
        elif direction == "behind":
            # arbitrary choice: always turn left to bring it into view
            action = "turn_left"
            visible_streak = 0
        else:
            # fallback, should not really happen with current label set
            action = "idle"

    # write back updated state
    state["last_dir"] = last_dir
    state["visible_streak"] = visible_streak
    state["steps_since_last_visible"] = steps_since_last_visible
    state["turn_side"] = turn_side

    return action

    