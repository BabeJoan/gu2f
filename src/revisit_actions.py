from __future__ import annotations

from typing import Iterable, List


VALID_BACKTRACK_ACTIONS = {"move_forward", "turn_left", "turn_right", "stop"}


def invert_action_chain(
    actions: Iterable[str],
    turn_around_action: str = "turn_right",
    turn_around_steps: int = 6,
) -> List[str]:
    actions = [action for action in actions if action in VALID_BACKTRACK_ACTIONS and action != "stop"]
    if not actions:
        return []

    reversed_actions = list(reversed(actions))

    inverse: List[str] = []

    entered_backward_mode = False

    for action in reversed_actions:

        # 第一次遇到 forward
        if action == "move_forward":

            if not entered_backward_mode:
                inverse.extend([turn_around_action] * turn_around_steps)
                entered_backward_mode = True

            inverse.append("move_forward")

        elif action == "turn_left":
            inverse.append("turn_right")

        elif action == "turn_right":
            inverse.append("turn_left")

    # 如果真的进入了 backward mode
    # 最后再转回来
    if entered_backward_mode:
        inverse.extend([turn_around_action] * turn_around_steps)

    return inverse


def action_dicts(actions: Iterable[str]) -> List[dict[str, str]]:
    return [{"action": action} for action in actions if action in VALID_BACKTRACK_ACTIONS]
