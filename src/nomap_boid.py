from __future__ import annotations

from typing import Any, Dict, List, Optional

# Pipeline stages (which prompt module / behavior runs)
STAGE_INITIALIZATION = "initialization"
STAGE_SEARCH = "search"
STAGE_NAVIGATION = "navigation"
STAGE_CROSS_DOOR = "cross_door"
STAGE_REVISIT_TRAVEL = "search_revisit"

# BOID desires (dynamic goals)
DESIRE_FIND_TARGET = "find_target"
DESIRE_FIND_DOORWAY = "find_doorway"
DESIRE_LEAVE_ROOM = "leave_room"
DESIRE_EXPLORE_ROOM = "explore_room"
DESIRE_EXPLORE_HALLWAY = "explore_hallway"
DESIRE_REVISIT_MEMORY = "revisit_memory"
DESIRE_CROSS_DOOR = "cross_door"

VALID_DESIRES = {
    DESIRE_FIND_TARGET,
    DESIRE_FIND_DOORWAY,
    DESIRE_LEAVE_ROOM,
    DESIRE_EXPLORE_ROOM,
    DESIRE_EXPLORE_HALLWAY,
    DESIRE_REVISIT_MEMORY,
    DESIRE_CROSS_DOOR,
}

DESIRE_ALIASES = {
    "find target": DESIRE_FIND_TARGET,
    "find_target": DESIRE_FIND_TARGET,
    "find doorway": DESIRE_FIND_DOORWAY,
    "find_doorway": DESIRE_FIND_DOORWAY,
    "leave room": DESIRE_LEAVE_ROOM,
    "leave_room": DESIRE_LEAVE_ROOM,
    "explore room": DESIRE_EXPLORE_ROOM,
    "explore_room": DESIRE_EXPLORE_ROOM,
    "explore hallway": DESIRE_EXPLORE_HALLWAY,
    "explore_hallway": DESIRE_EXPLORE_HALLWAY,
    "revisit_memory": DESIRE_REVISIT_MEMORY,
    "revisit memory": DESIRE_REVISIT_MEMORY,
    "cross_door": DESIRE_CROSS_DOOR,
    "cross door": DESIRE_CROSS_DOOR,
    "walk_through_door": DESIRE_CROSS_DOOR,
}


def normalize_desire(raw: str) -> str:
    key = str(raw or "").strip().lower()
    if key in VALID_DESIRES:
        return key
    return DESIRE_ALIASES.get(key, DESIRE_EXPLORE_ROOM)


def init_boid_state() -> Dict[str, Any]:
    return {
        "pipeline_stage": STAGE_INITIALIZATION,
        "stage": STAGE_INITIALIZATION,
        "init_turns": 0,
        "frame_idx": 0,
        "belief": {
            "target_visible": False,
            "current_room_id": None,
            "doors_in_view": [],
            "visited_room_ids": [],
            "rooms_explored": {},
        },
        "desire": DESIRE_EXPLORE_ROOM,
        "intention": {
            "subgoal": "",
            "focus": "current room",
            "nav_target": None,
            "active_door_id": None,
            "revisit": None,
        },
        "search": {
            "mode": "frontier",
            "selected_frontier": None,
            "subgoal": "",
        },
        "obligation": {
            "obstacle_avoidance": True,
        },
        "target_visible": 0,
        "current_desire": DESIRE_EXPLORE_ROOM,
        "current_subgoal": "",
        "focus_history": [],
        "stuck_escape_turns": 0,
    }


def sync_legacy_stage_fields(state: Dict[str, Any]) -> None:
    """Keep legacy keys used by older logging paths in sync with BOID."""
    state["stage"] = state.get("pipeline_stage", STAGE_SEARCH)
    state["current_desire"] = state.get("desire", DESIRE_EXPLORE_ROOM)
    state["current_subgoal"] = state.get("intention", {}).get("subgoal", "")


def set_pipeline_stage(state: Dict[str, Any], stage: str) -> None:
    state["pipeline_stage"] = stage
    state["stage"] = stage
    sync_legacy_stage_fields(state)


def set_desire(state: Dict[str, Any], desire: str, subgoal: str = "", focus: str = "") -> None:
    state["desire"] = normalize_desire(desire)
    intention = state.setdefault("intention", {})
    intention["subgoal"] = subgoal or focus or intention.get("subgoal", "")
    intention["focus"] = focus or subgoal or intention.get("focus", "current room")
    state["current_desire"] = state["desire"]
    state["current_subgoal"] = intention["subgoal"]
    sync_legacy_stage_fields(state)


def update_belief_from_memory(state: Dict[str, Any], memory: Dict[str, Any], sub_memory: Dict[str, Any]) -> None:
    belief = state.setdefault("belief", {})
    belief["current_room_id"] = memory.get("current_room")
    belief["visited_room_ids"] = list(memory.get("visited_rooms", []))
    belief["rooms_explored"] = dict(memory.get("rooms_explored", {}))
    doors = sub_memory.get("doors") if isinstance(sub_memory.get("doors"), list) else []
    belief["doors_in_view"] = doors


def intention_focus(state: Dict[str, Any]) -> str:
    intention = state.get("intention") or {}
    return str(intention.get("focus") or intention.get("subgoal") or "current room")


def dir_label_for_stage(state: Dict[str, Any]) -> str:
    stage = state.get("pipeline_stage", STAGE_SEARCH)
    desire = state.get("desire", DESIRE_EXPLORE_ROOM)
    return f"nomap_{stage}_{desire}"


FURNITURE_FOCUS_KEYWORDS = (
    "shelf",
    "bookshelf",
    "bookcase",
    "cabinet",
    "dresser",
    "nightstand",
    "red shelf",
    "corner",
)


def record_intention_focus(state: Dict[str, Any], focus: str) -> None:
    history = state.setdefault("focus_history", [])
    key = str(focus or "").strip().lower()
    if not key:
        return
    history.append(key)
    state["focus_history"] = history[-12:]


def is_focus_loop(state: Dict[str, Any], threshold: int = 3) -> bool:
    history = state.get("focus_history") or []
    if len(history) < threshold:
        return False
    recent = history[-threshold:]
    return len(set(recent)) == 1


def is_furniture_focus(focus: str) -> bool:
    text = str(focus or "").strip().lower()
    return any(word in text for word in FURNITURE_FOCUS_KEYWORDS)


def sanitize_explore_focus(
    focus: str,
    state: Dict[str, Any],
    memory: Optional[Dict[str, Any]] = None,
) -> str:
    """Avoid orbiting a single piece of furniture; steer toward doorways."""
    focus = str(focus or "current room").strip()
    if is_focus_loop(state) and is_furniture_focus(focus):
        return "doorway or hallway leading out of this area"
    if is_furniture_focus(focus) and memory:
        from src.space_memory import find_room_with_unexplored_door

        if find_room_with_unexplored_door(memory):
            return "nearest unexplored doorway or hallway"
    return focus


def prompt_kind_for_state(state: Dict[str, Any]) -> str:
    """
    Which high-level prompt family to use when (re)planning.
    """
    stage = state.get("pipeline_stage", STAGE_SEARCH)
    desire = state.get("desire", DESIRE_EXPLORE_ROOM)
    if stage == STAGE_NAVIGATION or desire == DESIRE_FIND_TARGET:
        return "navigation"
    if stage == STAGE_CROSS_DOOR or desire == DESIRE_CROSS_DOOR:
        return "cross_door"
    if desire == DESIRE_REVISIT_MEMORY:
        return "revisit_travel"
    if desire in {DESIRE_FIND_DOORWAY, DESIRE_LEAVE_ROOM, DESIRE_EXPLORE_HALLWAY}:
        return "search"
    return "explore"
