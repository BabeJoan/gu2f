from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from src.obstacle_avoidance import has_enough_forward_space
from src.prompts import (
    build_nomap_cross_door_success_prompt,
    build_nomap_door_step_prompt,
    normalize_yes_no,
    parse_nomap_door_step_answer,
)
from src.space_memory import (
    is_limited_furniture_view,
    mark_door_explored,
    mark_door_unexplored,
    mark_room_explored,
    object_overlap_with_room,
    pick_traversable_door_in_view,
    pick_unexplored_door,
    save_nomap_space_memory,
    verify_cross_door_success,
)

MAX_ALIGN_STEPS = 6
MAX_ADVANCE_STEPS = 12
MAX_STUCK_WITHOUT_FORWARD = 4


def init_cross_door_state(
    state: Dict[str, Any],
    memory: Dict[str, Any],
    sub_memory: Dict[str, Any],
    door: Optional[Dict[str, Any]],
    doors_now: list[Dict[str, Any]],
) -> Dict[str, Any]:
    from_room = memory.get("current_room")
    from_room_type = "unknown"
    if from_room and from_room in memory.get("rooms", {}):
        from_room_type = memory["rooms"][from_room].get("room_type", "unknown")

    bearing = "front"
    desc = "doorway"
    door_id = None
    if door:
        bearing = str(door.get("bearing", "front"))
        desc = str(door.get("description", "doorway"))
        door_id = door.get("door_id")
    elif doors_now:
        bearing = str(doors_now[0].get("bearing", "front"))
        desc = str(doors_now[0].get("description", "doorway"))

    baseline_overlap = 0.0
    if from_room and from_room in memory.get("rooms", {}):
        baseline_overlap = object_overlap_with_room(
            memory["rooms"][from_room],
            sub_memory.get("visible_objects") or [],
        )

    cd = {
        "phase": "align",
        "door_id": door_id,
        "from_room": from_room,
        "from_room_type": from_room_type,
        "baseline_overlap": baseline_overlap,
        "bearing": bearing,
        "description": desc,
        "align_steps": 0,
        "advance_steps": 0,
        "stuck_without_forward": 0,
    }
    state["cross_door"] = cd
    state.setdefault("intention", {})["active_door_id"] = door_id
    return cd


def _door_still_in_view(sub_memory: Dict[str, Any], description: str) -> bool:
    doors = pick_traversable_door_in_view(sub_memory)
    if not doors:
        return False
    desc = str(description or "").lower()
    for door in doors:
        if desc in str(door.get("description", "")).lower():
            return True
        if any(tok in str(door.get("description", "")).lower() for tok in desc.split() if len(tok) > 3):
            return True
    return bool(doors)


def cross_door_step(
    state: Dict[str, Any],
    memory: Dict[str, Any],
    sub_memory: Dict[str, Any],
    target: str,
    rgb: np.ndarray,
    model: Any,
    depth_provider: Optional[Callable[[], Optional[np.ndarray]]],
    infer_lock: Any,
    obligation_on: bool,
) -> Tuple[str, bool, str, str]:
    """
    One closed-loop cross-door step.

    Returns: (action, finished, outcome, raw_vlm_answer)
      outcome: "" | "success" | "failure"
    """
    cd = state.get("cross_door") or {}
    phase = cd.get("phase", "align")
    desc = cd.get("description", "doorway")
    raw_answer = ""

    if phase == "align":
        prompt = build_nomap_door_step_prompt(target, desc, phase="align")
        with infer_lock:
            out = model.infer(rgb, prompt)
        raw_answer = out.get("answer", "")
        parsed = parse_nomap_door_step_answer(raw_answer)
        cd["align_steps"] = int(cd.get("align_steps", 0)) + 1
        centered = parsed.get("door_centered") == "yes"
        if centered or cd["align_steps"] >= MAX_ALIGN_STEPS:
            cd["phase"] = "advance"
            print(f"[DEBUG][NoMap][CrossDoor] align done centered={centered} steps={cd['align_steps']}")
        action = parsed.get("single_action", "turn_right")
        state["cross_door"] = cd
        return action, False, "", raw_answer

    # advance phase — at most one forward per step when depth allows
    advance_steps = int(cd.get("advance_steps", 0))
    if advance_steps > 0 and advance_steps % 2 == 0:
        ok, reason = verify_cross_door_success(memory, cd, sub_memory, model, rgb, infer_lock)
        print(f"[DEBUG][NoMap][CrossDoor] verify advance={advance_steps} ok={ok} reason={reason}")
        if ok:
            state["cross_door"] = cd
            return "turn_right", True, "success", reason

    if advance_steps >= MAX_ADVANCE_STEPS:
        state["cross_door"] = cd
        return "turn_right", True, "failure", "max_advance_steps"

    depth = depth_provider() if depth_provider is not None else None
    forward_clear = has_enough_forward_space(depth)
    door_visible = _door_still_in_view(sub_memory, desc)

    if forward_clear and door_visible:
        cd["advance_steps"] = advance_steps + 1
        cd["stuck_without_forward"] = 0
        action = "move_forward"
        state["cross_door"] = cd
        print(
            f"[DEBUG][NoMap][CrossDoor] forward step {cd['advance_steps']}/{MAX_ADVANCE_STEPS} "
            f"door_visible={door_visible}"
        )
        return action, False, "", raw_answer

    cd["stuck_without_forward"] = int(cd.get("stuck_without_forward", 0)) + 1
    if cd["stuck_without_forward"] >= MAX_STUCK_WITHOUT_FORWARD:
        state["cross_door"] = cd
        return "turn_left", True, "failure", "blocked_or_lost_door"

    prompt = build_nomap_door_step_prompt(target, desc, phase="advance")
    with infer_lock:
        out = model.infer(rgb, prompt)
    raw_answer = out.get("answer", "")
    parsed = parse_nomap_door_step_answer(raw_answer)
    action = parsed.get("single_action", "turn_left")
    if parsed.get("door_centered") == "yes" and forward_clear:
        cd["advance_steps"] = advance_steps + 1
        cd["stuck_without_forward"] = 0
        action = "move_forward"
    state["cross_door"] = cd
    return action, False, "", raw_answer


def finalize_cross_door(
    session_id: str,
    state: Dict[str, Any],
    memory: Dict[str, Any],
    sub_memory: Dict[str, Any],
    outcome: str,
) -> None:
    cd = state.pop("cross_door", {})
    door_id = cd.get("door_id") or state.get("intention", {}).get("active_door_id")
    from_room = cd.get("from_room") or memory.get("current_room")

    if outcome == "success":
        if door_id and from_room:
            mark_door_explored(memory, from_room, door_id)
            mark_room_explored(memory, from_room, explored=True)
        if not is_limited_furniture_view(
            str(sub_memory.get("room_type") or "unknown"),
            sub_memory.get("visible_objects") or [],
            str(sub_memory.get("description") or ""),
            sub_memory=sub_memory,
        ):
            state["pending_force_new_room"] = True
        print(f"[DEBUG][NoMap][CrossDoor] SUCCESS from_room={from_room} door={door_id}")
    else:
        if door_id and from_room:
            mark_door_unexplored(memory, from_room, door_id)
        print(f"[DEBUG][NoMap][CrossDoor] FAILURE from_room={from_room} door={door_id} -> rollback")

    state.setdefault("intention", {})["active_door_id"] = None
    save_nomap_space_memory(session_id, memory)
