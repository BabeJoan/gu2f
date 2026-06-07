from __future__ import annotations

import os
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from time import time
from typing import Callable, Dict, List, Any, Optional

import numpy as np


from src.prompts import (
    build_visibility_prompt,
    extract_scene_graph_from_response,
    sgg_prompt,
    build_navigation_prompt,
    build_search_direction_prompt,
    normalize_yes_no,
    build_agent_action_queue,
    build_scene_graph_prompt,
    build_nomap_scene_understanding_prompt,
    build_nomap_room_identity_prompt,
    build_nomap_search_prompt,
    build_nomap_frontier_search_prompt,
    parse_nomap_search_plan,
    build_nomap_explore_surroundings_prompt,
    build_nomap_room_match_prompt,
    normalize_nomap_room_match_answer,
    extract_nomap_json,
)
from src.space_memory import (
    GlobalSceneGraph,
    get_scene_graph,
    update_scene_graph,
    get_nomap_space_memory,
    merge_nomap_space_memory,
    format_nomap_memory_for_prompt,
    format_scene_understanding_context,
    pick_unexplored_traversable_door,
    pick_traversable_door_in_view,
    mark_room_explored,
    select_semantic_frontier,
    normalize_semantic_frontiers,
    save_nomap_space_memory,
    is_limited_furniture_view,
    find_room_with_unexplored_door,
)
from src.revisit_actions import action_dicts, invert_action_chain
from src.obstacle_avoidance import next_depth_safe_action
from src.door_macros import action_dicts_from_strings
from src.cross_door_controller import (
    init_cross_door_state,
    cross_door_step,
    finalize_cross_door,
)
from src.session_paths import get_session_dirs
from src.nomap_boid import (
    init_boid_state,
    set_pipeline_stage,
    set_desire,
    update_belief_from_memory,
    intention_focus,
    dir_label_for_stage,
    STAGE_INITIALIZATION,
    STAGE_SEARCH,
    STAGE_NAVIGATION,
    STAGE_REVISIT_TRAVEL,
    STAGE_CROSS_DOOR,
    DESIRE_CROSS_DOOR,
    DESIRE_REVISIT_MEMORY,
    DESIRE_FIND_TARGET,
    DESIRE_EXPLORE_ROOM,
    normalize_desire,
    sync_legacy_stage_fields,
    record_intention_focus,
    is_focus_loop,
    sanitize_explore_focus,
    DESIRE_FIND_DOORWAY,
    DESIRE_LEAVE_ROOM,
)
from src.seman_nav import (
    NAV_ABLATION_BASELINE,
    NAV_ABLATION_WAYPOINT_CHECK,
    NAV_ABLATION_REPLAN_CHECK,
    NAV_ABLATION_STEP_CHECK,
    NAV_ABLATION_STEP_CHECK_NO_REPLAN,
    build_navigation_semantic_metric_prompt,
    build_target_within_1m_prompt,
    build_waypoint_reached_prompt,
    get_nav_ablation_mode,
    parse_navigation_steps,
    parse_semantic_waypoints,
    parse_metric_plan,
    parse_target_within_1m,
    parse_waypoint_check,
    metric_plan_to_actions,
    split_metric_plan_by_waypoints,
)
# Global action sequences per session: session_id -> list[dict[str, str]]
ACTION_SEQUENCES: Dict[str, List[Dict[str, str]]] = {}

# Global executed action history per session: session_id -> list[str]
ACTION_HISTORY: Dict[str, List[str]] = {}


# Session state for search-adaptive policy
# target_visible: 0 = not found / searching, 1 = found and in direction navigation
SESSION_STATE: Dict[str, Dict[str, int]] = {}

# Separate NoMap state. Keep this isolated from existing policy state so ablation
# runs can switch policies without sharing queued actions or memory.
NOMAP_SESSION_STATE: Dict[str, Dict[str, Any]] = {}
NOMAP_ACTION_SEQUENCES: Dict[str, List[Dict[str, str]]] = {}
NOMAP_RAW_ACTION_HISTORY: Dict[str, List[str]] = {}
NOMAP_MODEL_INFER_LOCK = threading.Lock()

NOMAP_INIT_TURNS = 12
NOMAP_NAV_REACQUIRE_TURNS = 12


def save_nomap_frame_memory_debug(
    session_id: str,
    frame_idx: int,
    raw_scene_answer: str,
    parsed_sub_memory: Dict[str, Any],
    merged_global_memory: Dict[str, Any],
    room_identity: Optional[Dict[str, Any]] = None,
) -> None:
    session_dir, _, _ = get_session_dirs(session_id)
    debug_dir = os.path.join(session_dir, "memory_debug")
    os.makedirs(debug_dir, exist_ok=True)
    debug_path = os.path.join(debug_dir, f"frame_{int(frame_idx):04d}.json")
    payload = {
        "frame": int(frame_idx),
        "raw_scene_answer": raw_scene_answer,
        "parsed_sub_memory": parsed_sub_memory,
        "room_identity": room_identity or {},
        "merged_global_memory": merged_global_memory,
    }
    try:
        with open(debug_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN][NoMap][Debug] failed to save memory debug {debug_path}: {e}")


def get_action_sequence(session_id: str) -> list[dict]:
    """Get the current action sequence for a session."""
    return ACTION_SEQUENCES.get(session_id, [])


def set_action_sequence(session_id: str, actions: list[dict]) -> None:
    """Set the action sequence for a session."""
    ACTION_SEQUENCES[session_id] = actions


def pop_next_action(session_id: str) -> Any:
    """Pop and return the next action dict from the sequence, or None if empty."""
    seq = get_action_sequence(session_id)
    if seq:
        action = seq.pop(0)
        set_action_sequence(session_id, seq)
        return action
    return None


def get_action_history(session_id: str) -> List[str]:
    return ACTION_HISTORY.get(session_id, [])


def append_action_history(session_id: str, action: str) -> None:
    desc = format_action_description(action)
    if desc is None:
        return
    history = get_action_history(session_id)[:]
    history.append(desc)
    ACTION_HISTORY[session_id] = history[-100:]
    raw_history = NOMAP_RAW_ACTION_HISTORY.get(session_id, [])[:]
    raw_history.append(action)
    NOMAP_RAW_ACTION_HISTORY[session_id] = raw_history[-10000:]


def get_nomap_action_sequence(session_id: str) -> list[dict]:
    return NOMAP_ACTION_SEQUENCES.get(session_id, [])


def set_nomap_action_sequence(session_id: str, actions: list[dict]) -> None:
    NOMAP_ACTION_SEQUENCES[session_id] = actions[:]


def pop_next_nomap_action(session_id: str) -> Any:
    seq = get_nomap_action_sequence(session_id)
    if seq:
        action = seq.pop(0)
        set_nomap_action_sequence(session_id, seq)
        return action
    return None


def push_front_nomap_action(session_id: str, action: str) -> None:
    seq = get_nomap_action_sequence(session_id)
    set_nomap_action_sequence(session_id, [{"action": action}] + seq)


def execute_first_nomap_action(
    session_id: str,
    dir_answer: str,
    fallback: str = "turn_right",
    max_len: int = 8,
    append_stop: bool = False,
    depth_provider: Optional[Callable[[], Optional[np.ndarray]]] = None,
    obstacle_avoidance_enabled: bool = False,
) -> str:
    action_sequence = build_agent_action_queue(dir_answer, max_len=max_len)
    if append_stop:
        action_sequence.append({"action": "stop"})
    if action_sequence:
        set_nomap_action_sequence(session_id, action_sequence[1:])
        action = action_sequence[0].get("action", fallback)
    else:
        action = fallback
    if obstacle_avoidance_enabled:
        action = next_depth_safe_action(
            action,
            depth_provider,
            pop_pending_action=lambda: pop_next_nomap_action(session_id),
            fallback=fallback,
            preserve_current_action=lambda preserved: push_front_nomap_action(session_id, preserved),
        )
    append_action_history(session_id, action)
    return action


def execute_first_nomap_revisit_action(session_id: str, fallback: str = "turn_right") -> str:
    pending_action = pop_next_nomap_action(session_id)
    action = pending_action.get("action", fallback) if pending_action else fallback
    append_action_history(session_id, action)
    return action


def build_nomap_backtrack_actions(
    session_id: str,
    target_frame: int,
    history_end: Optional[int] = None,
) -> List[Dict[str, str]]:
    raw_history = NOMAP_RAW_ACTION_HISTORY.get(session_id, [])
    if history_end is not None:
        raw_history = raw_history[: max(0, int(history_end))]
    start_idx = max(0, int(target_frame) - 1)
    actions_to_invert = raw_history[start_idx:]
    inverse_actions = invert_action_chain(actions_to_invert)
    print(
        f"[DEBUG][NoMap][Revisit] target_frame={target_frame} "
        f"history_end={history_end} inverse_actions={inverse_actions}"
    )
    return action_dicts(inverse_actions)


def _execute_pending_nomap_action(
    session_id: str,
    pending_action: dict,
    depth_provider: Optional[Callable[[], Optional[np.ndarray]]],
    fallback: str,
    obstacle_avoidance: bool,
) -> str:
    action = pending_action.get("action", fallback)
    if obstacle_avoidance and state_obstacle_enabled():
        action = next_depth_safe_action(
            action,
            depth_provider,
            pop_pending_action=lambda: pop_next_nomap_action(session_id),
            fallback=fallback,
            preserve_current_action=lambda preserved: push_front_nomap_action(session_id, preserved),
        )
    append_action_history(session_id, action)
    return action


def state_obstacle_enabled() -> bool:
    return True


# =============================================================================
# NAVIGATION METHOD CONFIGURATION
# =============================================================================
# The nomap_policy function includes a run_navigation() that supports multiple
# navigation methods. Switch between them in gu2f/config/nomap_config.json:
#
#   {"navigation": {"nav_ablation": "baseline"}}
#
# Optional environment overrides still work:
#   NOMAP_CONFIG_FILE=/path/to/nomap_config.json
#   NOMAP_NAV_ABLATION=waypoint_check
#   NOMAP_DEPTH_GATE=footprint
# =============================================================================

def nomap_policy(
    session_id: str,
    target: str,
    rgb: np.ndarray,
    MODEL,
    depth_provider: Optional[Callable[[], Optional[np.ndarray]]] = None,
) -> tuple[str, str, str, str, str]:
    """
    BOID-inspired NoMap policy (Belief / Obligation / Intention / Desire).

    Pipeline stages drive which prompts run:
      initialization -> search | navigation | cross_door | revisit_travel

    Returns: (action, dir_label, vis_answer, yes_no, dir_answer)
    """
    if session_id not in NOMAP_SESSION_STATE:
        NOMAP_SESSION_STATE[session_id] = init_boid_state()

    state = NOMAP_SESSION_STATE[session_id]
    state["frame_idx"] = int(state.get("frame_idx", 0)) + 1
    frame_idx = state["frame_idx"]
    if state.get("pipeline_stage") not in {STAGE_INITIALIZATION, STAGE_SEARCH, STAGE_NAVIGATION, STAGE_REVISIT_TRAVEL}:
        print(f"[DEBUG][NoMap] normalize legacy stage {state.get('pipeline_stage')} -> search")
        set_pipeline_stage(state, STAGE_SEARCH)
        set_nomap_action_sequence(session_id, [])
        state.pop("cross_door", None)
        state.pop("revisit_target_type", None)
        state.pop("revisit_target", None)
        state.pop("revisit_room_id", None)
        state.pop("revisit_frame", None)
    obligation_on = bool(state.get("obligation", {}).get("obstacle_avoidance", True))
    scene_answer = ""
    vis_answer = ""
    yes_no = "no"
    dir_answer = ""

    def visibility_task() -> tuple[str, str]:
        vis_prompt = build_visibility_prompt(target)
        with NOMAP_MODEL_INFER_LOCK:
            vis_out = MODEL.infer(rgb, vis_prompt)
        raw_vis = vis_out.get("answer", "")
        return raw_vis, normalize_yes_no(raw_vis) or "no"

    def current_depth() -> Optional[np.ndarray]:
        return depth_provider() if depth_provider is not None else None

    def execute_semantic_nav_action(
        action: str,
        scene_answer: str = "",
        yes_no: str = "yes",
        dir_answer: str = "",
        status: str = "nomap_navigation_semantic_pending",
        preserve_current_action: Optional[Callable[[str], None]] = None,
    ) -> tuple[str, str, str, str, str]:
        if obligation_on and state_obstacle_enabled():
            action = next_depth_safe_action(
                action,
                depth_provider,
                pop_pending_action=lambda: None,
                fallback="turn_right",
                preserve_current_action=preserve_current_action,
            )
        append_action_history(session_id, action)
        return action, status, scene_answer, yes_no, dir_answer

    def make_semantic_nav_state(
        nav_answer: str,
        mode: str,
        replans: int = 0,
    ) -> Dict[str, Any]:
        stages = parse_navigation_steps(nav_answer, turn_step_deg=30, move_step_m=0.25)
        if stages:
            waypoints = [stage.waypoint for stage in stages]
        else:
            metric_plan = parse_metric_plan(nav_answer)
            waypoints = parse_semantic_waypoints(nav_answer)
            stages = split_metric_plan_by_waypoints(
                metric_plan,
                waypoints,
                turn_step_deg=30,
                move_step_m=0.25,
            )
        nav_state = {
            "mode": mode,
            "target": target,
            "nav_answer": nav_answer,
            "waypoints": waypoints,
            "stages": [
                {
                    "waypoint": stage.waypoint,
                    "reached_if": stage.reached_if,
                    "metric_plan": stage.metric_plan,
                    "actions": stage.actions,
                }
                for stage in stages
            ],
            "stage_idx": 0,
            "pending_stage_actions": stages[0].actions[:] if stages else [],
            "checks": 0,
            "replans": replans,
            "executed_since_check": 0,
        }
        print(
            f"[DEBUG][NoMap][NavAblation] mode={mode} "
            f"waypoints={waypoints} stages={nav_state['stages']}"
        )
        return nav_state

    def check_target_within_1m() -> tuple[Optional[float], str]:
        prompt = build_target_within_1m_prompt(target)
        depth = current_depth()
        with NOMAP_MODEL_INFER_LOCK:
            out = MODEL.infer([rgb, depth], prompt)
        answer = out.get("answer", "")
        distance_m = parse_target_within_1m(answer)
        print(f"[DEBUG][NoMap][NavAblation] target_distance_m={distance_m} raw={answer}")
        return distance_m, answer

    def plan_semantic_navigation(mode: str, replans: int = 0) -> tuple[Dict[str, Any], str]:
        nav_prompt = build_navigation_semantic_metric_prompt(target)
        depth = current_depth()
        with NOMAP_MODEL_INFER_LOCK:
            nav_out = MODEL.infer([rgb, depth], nav_prompt)
        nav_answer = nav_out.get("answer", "")
        print(
            f"[DEBUG][NoMap][BOID] navigation desire={state['desire']} "
            f"mode={mode}\n{nav_answer}"
        )
        nav_state = make_semantic_nav_state(nav_answer, mode, replans=replans)
        state["semantic_nav"] = nav_state
        return nav_state, nav_answer

    def start_reacquire_target(
        nav_state: Dict[str, Any],
        reason: str = "",
    ) -> tuple[str, str, str, str, str]:
        nav_state["phase"] = "reacquire_target"
        nav_state["reacquire_turns"] = 0
        nav_state["reacquire_reason"] = reason
        state["semantic_nav"] = nav_state
        print(f"[DEBUG][NoMap][NavAblation] start reacquire target: {reason}")
        return execute_semantic_nav_action(
            "turn_left",
            "",
            "no",
            reason,
            "nomap_navigation_reacquire",
        )

    def run_reacquire_target_step(
        nav_state: Dict[str, Any],
    ) -> tuple[str, str, str, str, str]:
        raw_vis, visible = visibility_task()
        if visible == "yes":
            distance_m, distance_answer = check_target_within_1m()
            if distance_m is not None and distance_m < 1.0:
                nav_state["target_distance_m"] = distance_m
                return execute_semantic_nav_action(
                    "stop",
                    "",
                    visible,
                    distance_answer,
                    "nomap_navigation_done",
                )
            nav_state["phase"] = "follow_plan"
            replans = int(nav_state.get("replans", 0))
            mode = nav_state.get("mode", get_nav_ablation_mode())
            new_state, nav_answer = plan_semantic_navigation(mode, replans=replans)
            new_state["max_replans"] = int(nav_state.get("max_replans", 3))
            return run_semantic_navigation_step(new_state, "", visible, nav_answer)

        turns = int(nav_state.get("reacquire_turns", 0)) + 1
        nav_state["reacquire_turns"] = turns
        if turns >= NOMAP_NAV_REACQUIRE_TURNS:
            return fallback_navigation_plan(
                "",
                visible,
                reason=f"target not visible after {turns} reacquire turns",
            )
        return execute_semantic_nav_action(
            "turn_left",
            "",
            visible,
            raw_vis,
            "nomap_navigation_reacquire",
        )

    def fallback_navigation_plan(
        scene_answer: str = "",
        yes_no: str = "yes",
        reason: str = "",
    ) -> tuple[str, str, str, str, str]:
        if reason:
            print(f"[WARN][NoMap][NavAblation] fallback to qualitative navigation: {reason}")
        state["semantic_nav"] = {"mode": NAV_ABLATION_BASELINE, "fallback_reason": reason}
        nav_prompt = build_navigation_prompt(target)
        with NOMAP_MODEL_INFER_LOCK:
            nav_out = MODEL.infer(rgb, nav_prompt)
        dir_answer = nav_out.get("answer", "")
        action = execute_first_nomap_action(
            session_id,
            dir_answer,
            fallback="stop",
            max_len=8,
            append_stop=True,
            depth_provider=depth_provider,
            obstacle_avoidance_enabled=obligation_on,
        )
        return action, dir_label_for_stage(state), scene_answer, yes_no, dir_answer

    def check_current_semantic_waypoint(nav_state: Dict[str, Any]) -> tuple[bool, bool, str]:
        stages = nav_state.get("stages") or []
        stage_idx = int(nav_state.get("stage_idx", 0))
        if stage_idx >= len(stages):
            return True, True, "all stages finished"

        current_stage = stages[stage_idx]
        waypoint = current_stage.get("waypoint") or target
        reached_if = current_stage.get("reached_if", "")
        mode = nav_state.get("mode", NAV_ABLATION_BASELINE)
        prompt = build_waypoint_reached_prompt(
            target,
            waypoint,
            reached_if=reached_if,
            replan_check=(mode == NAV_ABLATION_REPLAN_CHECK),
        )
        depth = current_depth()
        with NOMAP_MODEL_INFER_LOCK:
            out = MODEL.infer([rgb, depth], prompt)
        raw_answer = out.get("answer", "")
        parsed = parse_waypoint_check(raw_answer)
        nav_state["checks"] = int(nav_state.get("checks", 0)) + 1
        reached = parsed.get("reached") == "yes"
        continue_old = parsed.get("continue_old_plan") == "yes"
        reason = parsed.get("replan_reason") or parsed.get("reasoning") or raw_answer
        print(
            f"[DEBUG][NoMap][NavAblation] check waypoint={waypoint!r} "
            f"reached={reached} continue_old={continue_old} raw={raw_answer}"
        )
        return reached, continue_old, reason

    def advance_semantic_nav_stage(nav_state: Dict[str, Any]) -> Optional[str]:
        nav_state["stage_idx"] = int(nav_state.get("stage_idx", 0)) + 1
        nav_state["executed_since_check"] = 0
        stages = nav_state.get("stages") or []
        stage_idx = int(nav_state.get("stage_idx", 0))
        if stage_idx >= len(stages):
            nav_state["pending_stage_actions"] = []
            return None
        actions = list(stages[stage_idx].get("actions") or [])
        nav_state["pending_stage_actions"] = actions
        return stages[stage_idx].get("waypoint")

    def replan_semantic_navigation(
        nav_state: Dict[str, Any],
        scene_answer: str = "",
        yes_no: str = "yes",
        reason: str = "",
    ) -> tuple[str, str, str, str, str]:
        replans = int(nav_state.get("replans", 0)) + 1
        max_replans = int(nav_state.get("max_replans", 3))
        if replans > max_replans:
            print(f"[WARN][NoMap][NavAblation] max replans reached after {reason}; continuing with fallback navigation")
            return fallback_navigation_plan(
                scene_answer,
                yes_no,
                reason=f"max replans reached after {reason}",
            )
        mode = nav_state.get("mode", get_nav_ablation_mode())
        raw_vis, visible = visibility_task()
        if visible != "yes":
            return start_reacquire_target(nav_state, reason=f"replan requested but target visibility={visible}")

        new_state, nav_answer = plan_semantic_navigation(mode, replans=replans)
        new_state["max_replans"] = max_replans
        return run_semantic_navigation_step(new_state, scene_answer, yes_no, nav_answer)

    def run_semantic_navigation_step(
        nav_state: Optional[Dict[str, Any]] = None,
        scene_answer: str = "",
        yes_no: str = "yes",
        dir_answer: str = "",
    ) -> tuple[str, str, str, str, str]:
        nav_state = nav_state or state.get("semantic_nav") or {}
        if nav_state.get("phase") == "reacquire_target":
            return run_reacquire_target_step(nav_state)

        mode = nav_state.get("mode", NAV_ABLATION_BASELINE)
        stages = nav_state.get("stages") or []
        stage_idx = int(nav_state.get("stage_idx", 0))
        if mode == NAV_ABLATION_BASELINE or not stages:
            return fallback_navigation_plan(scene_answer, yes_no, reason="empty semantic nav state")

        def preserve_semantic_action(preserved: str) -> None:
            nav_state["pending_stage_actions"] = [preserved] + list(nav_state.get("pending_stage_actions") or [])

        step_check_modes = {NAV_ABLATION_STEP_CHECK, NAV_ABLATION_STEP_CHECK_NO_REPLAN}
        if mode in step_check_modes and int(nav_state.get("executed_since_check", 0)) > 0:
            reached, continue_old, reason = check_current_semantic_waypoint(nav_state)
            nav_state["executed_since_check"] = 0
            if reached:
                next_waypoint = advance_semantic_nav_stage(nav_state)
                if next_waypoint is None:
                    return execute_semantic_nav_action("stop", scene_answer, yes_no, dir_answer, "nomap_navigation_done")
                print(f"[DEBUG][NoMap][NavAblation] step_check advanced to {next_waypoint!r}")
            elif mode == NAV_ABLATION_STEP_CHECK_NO_REPLAN:
                print(f"[DEBUG][NoMap][NavAblation] step_check_no_replan keeps old plan: {reason}")
            elif not continue_old:
                return replan_semantic_navigation(nav_state, scene_answer, yes_no, reason)

        pending_actions = nav_state.get("pending_stage_actions") or []
        if pending_actions:
            action = pending_actions.pop(0)
            nav_state["pending_stage_actions"] = pending_actions
            nav_state["executed_since_check"] = int(nav_state.get("executed_since_check", 0)) + 1
            return execute_semantic_nav_action(
                action,
                scene_answer,
                yes_no,
                dir_answer,
                preserve_current_action=preserve_semantic_action,
            )

        reached, continue_old, reason = check_current_semantic_waypoint(nav_state)
        if reached:
            next_waypoint = advance_semantic_nav_stage(nav_state)
            if next_waypoint is None:
                return execute_semantic_nav_action("stop", scene_answer, yes_no, dir_answer, "nomap_navigation_done")
            pending_actions = nav_state.get("pending_stage_actions") or []
            if pending_actions:
                action = pending_actions.pop(0)
                nav_state["pending_stage_actions"] = pending_actions
                nav_state["executed_since_check"] = 1
                return execute_semantic_nav_action(
                    action,
                    scene_answer,
                    yes_no,
                    dir_answer,
                    preserve_current_action=preserve_semantic_action,
                )
            return run_semantic_navigation_step(nav_state, scene_answer, yes_no, dir_answer)

        if mode == NAV_ABLATION_STEP_CHECK_NO_REPLAN:
            print(f"[DEBUG][NoMap][NavAblation] step_check_no_replan stage exhausted; advancing despite failed check: {reason}")
            next_waypoint = advance_semantic_nav_stage(nav_state)
            if next_waypoint is None:
                return execute_semantic_nav_action("stop", scene_answer, yes_no, dir_answer, "nomap_navigation_done")
            pending_actions = nav_state.get("pending_stage_actions") or []
            if pending_actions:
                action = pending_actions.pop(0)
                nav_state["pending_stage_actions"] = pending_actions
                nav_state["executed_since_check"] = 1
                return execute_semantic_nav_action(
                    action,
                    scene_answer,
                    yes_no,
                    dir_answer,
                    preserve_current_action=preserve_semantic_action,
                )
            return run_semantic_navigation_step(nav_state, scene_answer, yes_no, dir_answer)

        if mode == NAV_ABLATION_REPLAN_CHECK and continue_old:
            pending_actions = nav_state.get("pending_stage_actions") or []
            if pending_actions:
                action = pending_actions.pop(0)
                nav_state["pending_stage_actions"] = pending_actions
                nav_state["executed_since_check"] = 1
                return execute_semantic_nav_action(
                    action,
                    scene_answer,
                    yes_no,
                    dir_answer,
                    preserve_current_action=preserve_semantic_action,
                )
        return replan_semantic_navigation(nav_state, scene_answer, yes_no, reason)

    def run_navigation(vis_answer: str, yes_no: str, scene_answer: str = "") -> tuple[str, str, str, str, str]:
        """
        Navigation module with pluggable ablation modes.
        
        Modes (controlled by gu2f/config/nomap_config.json, with optional env override):
        - 'baseline' (default): semantic → metric planning, execute full action sequence
        - 'waypoint_check': plan with waypoint checks after each stage completes
        - 'step_check': plan with checks after every step
        - 'step_check_no_replan': plan once, check every step, never replan
        - 'replan_check': plan with replan option when waypoint not reached
        """
        set_pipeline_stage(state, STAGE_NAVIGATION)
        set_desire(state, DESIRE_FIND_TARGET, subgoal=target, focus=target)
        state["target_visible"] = 1
        state.setdefault("belief", {})["target_visible"] = True
        set_nomap_action_sequence(session_id, [])

        distance_m, distance_answer = check_target_within_1m()
        if distance_m is not None and distance_m < 1.0:
            state["semantic_nav"] = {
                "mode": get_nav_ablation_mode(),
                "target_distance_m": distance_m,
                "target_distance_answer": distance_answer,
            }
            return execute_semantic_nav_action(
                "stop",
                scene_answer,
                yes_no,
                distance_answer,
                "nomap_navigation_done",
            )

        # Select navigation method based on ablation mode
        mode = get_nav_ablation_mode()
        print(f"[DEBUG][NoMap][Navigation] using mode={mode}")

        # --- Non-baseline modes: semantic planning with closed-loop checks ---
        if mode != NAV_ABLATION_BASELINE:
            nav_state, nav_answer = plan_semantic_navigation(mode)
            nav_state["max_replans"] = 3
            return run_semantic_navigation_step(nav_state, scene_answer, yes_no, nav_answer)

        # --- Baseline mode: semantic → metric planning with full action queue ---
        nav_prompt = build_navigation_semantic_metric_prompt(target)
        depth = current_depth()

        with NOMAP_MODEL_INFER_LOCK:
            nav_out = MODEL.infer([rgb, depth], nav_prompt)
        nav_answer = nav_out.get("answer", "")

        state["semantic_nav"] = {"mode": NAV_ABLATION_BASELINE, "nav_answer": nav_answer}

        print(
            f"[DEBUG][NoMap][BOID]"
            f" navigation desire={state['desire']} mode=baseline"
            f"\n{nav_answer}"
        )

        stages = parse_navigation_steps(nav_answer, turn_step_deg=30, move_step_m=0.25)
        if stages:
            primitive_actions = [action for stage in stages for action in stage.actions]
            print(f"[DEBUG][NoMap] parsed_step_stages={stages}")
        else:
            # Fallback for older outputs.
            metric_plan = parse_metric_plan(nav_answer)
            print(f"[DEBUG][NoMap] metric_plan={metric_plan}")
            primitive_actions = metric_plan_to_actions(
                metric_plan,
                turn_step_deg=30,
                move_step_m=0.25,
            )
        print(f"[DEBUG][NoMap] primitive_actions={primitive_actions}")

        # Fallback to a simple navigation action if parsing fails
        if not primitive_actions:
            print("[WARN][NoMap] failed to parse metric plan; continuing with turn_left")
            primitive_actions = ["turn_left"]

        dir_answer = "ACTION_SEQUENCE: " + ", ".join(primitive_actions)

        # Execute first action from queue
        action = execute_first_nomap_action(
            session_id,
            dir_answer,
            fallback="stop",
            max_len=len(primitive_actions),
            append_stop=True,
            depth_provider=depth_provider,
            obstacle_avoidance_enabled=obligation_on,
        )

        return (
            action,
            dir_label_for_stage(state),
            scene_answer,
            yes_no,
            dir_answer,
        )

    def frontier_seen_in_current_view(selected_frontier: Dict[str, Any], sub_memory: Dict[str, Any]) -> bool:
        current_frontiers = normalize_semantic_frontiers(sub_memory)
        if not current_frontiers:
            return False
        selected_type = str(selected_frontier.get("type") or "").strip().lower()
        selected_desc = str(selected_frontier.get("description") or "").strip().lower()
        selected_room = str(
            (selected_frontier.get("semantic_beyond") or {}).get("room_type")
            or selected_frontier.get("leads_to_room_type")
            or ""
        ).strip().lower()
        selected_words = {w for w in selected_desc.replace("_", " ").split() if len(w) > 2}
        selected_qloc = selected_frontier.get("qualitative_location")

        for frontier in current_frontiers:
            ftype = str(frontier.get("type") or "").strip().lower()
            desc = str(frontier.get("description") or "").strip().lower()
            room = str(frontier.get("leads_to_room_type") or "").strip().lower()
            words = {w for w in desc.replace("_", " ").split() if len(w) > 2}
            type_match = not selected_type or selected_type == ftype
            room_match = selected_room and selected_room != "unknown" and selected_room == room
            desc_match = bool(selected_words and words and selected_words & words)
            try:
                loc_match = int(selected_qloc) == int(frontier.get("qualitative_location", 0))
            except (TypeError, ValueError):
                loc_match = False
            if type_match and (room_match or desc_match or loc_match):
                return True
        return False

    def run_navigation_to_frontier(
        selected_frontier: Dict[str, Any],
        scene_answer: str,
        yes_no: str,
    ) -> tuple[str, str, str, str, str]:
        frontier_desc = selected_frontier.get("description") or selected_frontier.get("type") or "semantic frontier"
        nav_goal = f"approach the {frontier_desc}"
        set_pipeline_stage(state, STAGE_NAVIGATION)
        set_desire(state, DESIRE_EXPLORE_ROOM, subgoal=nav_goal, focus=str(frontier_desc))
        state["target_visible"] = 0
        state.setdefault("belief", {})["target_visible"] = False
        set_nomap_action_sequence(session_id, [])

        nav_prompt = build_navigation_semantic_metric_prompt(nav_goal)
        depth = current_depth()
        with NOMAP_MODEL_INFER_LOCK:
            nav_out = MODEL.infer([rgb, depth], nav_prompt)
        nav_answer = nav_out.get("answer", "")
        stages = parse_navigation_steps(nav_answer, turn_step_deg=30, move_step_m=0.25)
        if stages:
            primitive_actions = [action for stage in stages for action in stage.actions]
        else:
            metric_plan = parse_metric_plan(nav_answer)
            primitive_actions = metric_plan_to_actions(metric_plan, turn_step_deg=30, move_step_m=0.25)
        if not primitive_actions:
            qloc = int(selected_frontier.get("qualitative_location", 0))
            primitive_actions = ["move_forward"] if qloc == 0 else ["turn_left" if qloc < 0 else "turn_right"]
        dir_answer = "ACTION_SEQUENCE: " + ", ".join(primitive_actions)
        action = execute_first_nomap_action(
            session_id,
            dir_answer,
            fallback=primitive_actions[0] if primitive_actions else "turn_right",
            max_len=len(primitive_actions),
            depth_provider=depth_provider,
            obstacle_avoidance_enabled=obligation_on,
        )
        return action, dir_label_for_stage(state), scene_answer, yes_no, nav_answer

    def run_revisit_travel_step(
        memory: Dict[str, Any],
        sub_memory: Dict[str, Any],
        scene_answer: str,
        yes_no: str,
    ) -> tuple[str, str, str, str, str]:
        revisit = state.get("revisit") or {}
        selected_frontier = revisit.get("frontier") or state.get("search", {}).get("selected_frontier") or {}
        if selected_frontier and frontier_seen_in_current_view(selected_frontier, sub_memory):
            set_nomap_action_sequence(session_id, [])
            print(f"[DEBUG][NoMap][Revisit] frontier reacquired: {selected_frontier}")
            return run_navigation_to_frontier(selected_frontier, scene_answer, yes_no)

        pending_action = pop_next_nomap_action(session_id)
        if pending_action:
            action = _execute_pending_nomap_action(
                session_id,
                pending_action,
                depth_provider,
                "turn_right",
                obligation_on,
            )
            return action, dir_label_for_stage(state), scene_answer, yes_no, ""

        if selected_frontier and frontier_seen_in_current_view(selected_frontier, sub_memory):
            print(f"[DEBUG][NoMap][Revisit] frontier found after backtrack: {selected_frontier}")
            return run_navigation_to_frontier(selected_frontier, scene_answer, yes_no)

        rotate_count = int(revisit.get("rotate_count", 0))
        if rotate_count < NOMAP_NAV_REACQUIRE_TURNS:
            revisit["rotate_count"] = rotate_count + 1
            state["revisit"] = revisit
            action = "turn_right"
            append_action_history(session_id, action)
            return action, dir_label_for_stage(state), scene_answer, yes_no, "reacquire frontier by rotation"

        print(f"[WARN][NoMap][Revisit] failed to reacquire frontier: {selected_frontier}")
        set_pipeline_stage(state, STAGE_SEARCH)
        set_desire(state, DESIRE_FIND_DOORWAY, subgoal="find another semantic frontier", focus="doorway or hallway")
        state.pop("revisit", None)
        set_nomap_action_sequence(session_id, [])
        return run_explore_surroundings("doorway or hallway", scene_answer, yes_no, memory=memory)

    def apply_stuck_escape_if_needed(
        memory: Dict[str, Any], focus: str
    ) -> tuple[str, bool, Optional[str]]:
        focus = sanitize_explore_focus(focus, state, memory)
        record_intention_focus(state, focus)
        if is_focus_loop(state):
            print(f"[DEBUG][NoMap][BOID] focus loop detected: {focus!r} -> escape")
            set_desire(state, DESIRE_LEAVE_ROOM, subgoal="leave furniture area", focus="doorway or hallway")
            escape_queue = action_dicts_from_strings(
                ["turn_left", "turn_left", "move_forward", "move_forward", "move_forward"]
            )
            if escape_queue:
                set_nomap_action_sequence(session_id, escape_queue[1:])
                action = escape_queue[0].get("action", "turn_left")
                if obligation_on:
                    action = next_depth_safe_action(
                        action,
                        depth_provider,
                        pop_pending_action=lambda: pop_next_nomap_action(session_id),
                        fallback="turn_left",
                    )
                append_action_history(session_id, action)
                return "doorway or hallway", True, action
            return "doorway or hallway", True, "turn_left"
        return focus, False, None

    def run_explore_surroundings(
        focus: str,
        scene_answer: str = "",
        yes_no: str = "no",
        dir_answer: str = "",
        memory: Optional[Dict[str, Any]] = None,
    ) -> tuple[str, str, str, str, str]:
        set_pipeline_stage(state, STAGE_SEARCH)
        focus, escaped, escape_action = apply_stuck_escape_if_needed(memory or {}, focus)
        if escaped and escape_action:
            return escape_action, dir_label_for_stage(state), scene_answer, yes_no, dir_answer
        explore_prompt = build_nomap_explore_surroundings_prompt(
            target,
            focus,
            action_history=get_action_history(session_id),
        )
        with NOMAP_MODEL_INFER_LOCK:
            explore_out = MODEL.infer(rgb, explore_prompt)
        dir_answer = explore_out.get("answer", "")
        print(f"[DEBUG][NoMap][BOID] explore focus={focus} desire={state.get('desire')}")
        action = execute_first_nomap_action(
            session_id,
            dir_answer,
            fallback="turn_right",
            depth_provider=depth_provider,
            obstacle_avoidance_enabled=obligation_on,
        )
        return action, dir_label_for_stage(state), scene_answer, yes_no, dir_answer

    def run_search_plan(memory: Dict[str, Any], scene_answer: str, yes_no: str) -> tuple[str, str, str, str, str]:
        """Search module: desire + subgoal + action sequence (build_nomap_search_prompt)."""
        set_pipeline_stage(state, STAGE_SEARCH)
        memory_payload = format_nomap_memory_for_prompt(memory)
        search_prompt = build_nomap_search_prompt(
            target,
            memory_payload,
            action_history=get_action_history(session_id),
        )
        with NOMAP_MODEL_INFER_LOCK:
            search_out = MODEL.infer(rgb, search_prompt)
        dir_answer = search_out.get("answer", "")
        plan = parse_nomap_search_plan(dir_answer)
        desire = normalize_desire(plan.get("current_desire", state.get("desire", "explore_room")))
        subgoal = plan.get("subgoal") or intention_focus(state)
        focus = sanitize_explore_focus(subgoal, state, memory)
        set_desire(state, desire, subgoal=subgoal, focus=focus)
        record_intention_focus(state, focus)
        if is_focus_loop(state):
            esc_focus, _, _ = apply_stuck_escape_if_needed(memory, focus)
            return run_explore_surroundings(esc_focus, scene_answer, yes_no, dir_answer, memory=memory)
        print(f"[DEBUG][NoMap][BOID] search plan desire={desire} subgoal={subgoal} raw={dir_answer}")

        if desire == DESIRE_CROSS_DOOR:
            return start_cross_door_attempt(memory, sub_memory, scene_answer, yes_no, dir_answer)

        action = execute_first_nomap_action(
            session_id,
            dir_answer,
            fallback="turn_right",
            max_len=8,
            depth_provider=depth_provider,
            obstacle_avoidance_enabled=obligation_on,
        )
        return action, dir_label_for_stage(state), scene_answer, yes_no, dir_answer

    def run_cross_door_closed_loop(
        memory: Dict[str, Any],
        sub_memory: Dict[str, Any],
        scene_answer: str,
        yes_no: str,
    ) -> tuple[str, str, str, str, str]:
        """One closed-loop cross-door step (align / depth-gated forward / verify)."""
        action, finished, outcome, raw_cd = cross_door_step(
            state,
            memory,
            sub_memory,
            target,
            rgb,
            MODEL,
            depth_provider,
            NOMAP_MODEL_INFER_LOCK,
            obligation_on,
        )
        if obligation_on:
            action = next_depth_safe_action(
                action,
                depth_provider,
                pop_pending_action=lambda: None,
                fallback="turn_left",
            )
        append_action_history(session_id, action)
        if not finished:
            return action, "nomap_cross_door_step", scene_answer, yes_no, raw_cd

        finalize_cross_door(session_id, state, memory, sub_memory, outcome)
        set_pipeline_stage(state, STAGE_SEARCH)
        if outcome == "success":
            set_desire(state, "explore_room", subgoal="explore newly entered space", focus="new room")
            return action, "nomap_cross_door_success", scene_answer, yes_no, raw_cd
        set_desire(state, DESIRE_FIND_DOORWAY, subgoal="find another doorway", focus="doorway or hallway")
        return run_explore_surroundings("doorway or hallway", scene_answer, yes_no, raw_cd, memory=memory)

    def start_cross_door_attempt(
        memory: Dict[str, Any],
        sub_memory: Dict[str, Any],
        scene_answer: str,
        yes_no: str,
        dir_answer: str,
    ) -> tuple[str, str, str, str, str]:
        current_room = memory.get("current_room")
        door = pick_unexplored_traversable_door(memory, current_room)
        doors_now = pick_traversable_door_in_view(sub_memory)
        if not door and not doors_now:
            print("[DEBUG][NoMap][CrossDoor] no traversable door; fallback explore")
            return run_explore_surroundings("doorway or hallway", scene_answer, yes_no, dir_answer, memory=memory)

        desc = (door or doors_now[0]).get("description", "doorway")
        set_pipeline_stage(state, STAGE_CROSS_DOOR)
        set_desire(state, DESIRE_CROSS_DOOR, subgoal=f"walk through {desc}", focus=f"doorway: {desc}")
        set_nomap_action_sequence(session_id, [])
        init_cross_door_state(state, memory, sub_memory, door, doors_now)
        print(f"[DEBUG][NoMap][CrossDoor] start door={door or doors_now[0]} room={current_room}")
        return run_cross_door_closed_loop(memory, sub_memory, scene_answer, yes_no)

    def run_boid_search_step(
        memory: Dict[str, Any],
        sub_memory: Dict[str, Any],
        scene_answer: str,
        yes_no: str,
    ) -> tuple[str, str, str, str, str]:
        """Frontier-driven search: pick a semantic unexplored boundary and move toward it."""
        set_pipeline_stage(state, STAGE_SEARCH)
        selected_frontier = select_semantic_frontier(memory, target, sub_memory)
        if not selected_frontier:
            set_desire(
                state,
                DESIRE_FIND_DOORWAY,
                subgoal="locate a semantic frontier such as a doorway, hallway, or opening",
                focus="doorway or hallway",
            )
            return run_explore_surroundings("doorway or hallway", scene_answer, yes_no, memory=memory)

        frontier_desc = selected_frontier.get("description") or selected_frontier.get("type") or "semantic frontier"
        frontier_room = selected_frontier.get("room_id") or memory.get("current_room") or "current room"
        source = selected_frontier.get("source", "memory")
        if source == "current_view":
            subgoal = f"explore frontier {frontier_desc} in current view"
        else:
            frame = selected_frontier.get("selected_frame")
            subgoal = f"recover remembered frontier {frontier_desc} from {frontier_room} last seen at frame {frame}"
        focus = str(frontier_desc)
        set_desire(state, DESIRE_EXPLORE_ROOM, subgoal=subgoal, focus=focus)
        state["search"] = {
            "mode": "frontier",
            "selected_frontier": selected_frontier,
            "subgoal": subgoal,
        }
        record_intention_focus(state, focus)

        if source == "current_view":
            print(f"[DEBUG][NoMap][FrontierSearch] current-view frontier -> navigation: {selected_frontier}")
            return run_navigation_to_frontier(selected_frontier, scene_answer, yes_no)

        target_frame = selected_frontier.get("selected_frame")
        if target_frame is not None:
            history_end = len(NOMAP_RAW_ACTION_HISTORY.get(session_id, []))
            revisit_actions = build_nomap_backtrack_actions(session_id, int(target_frame), history_end=history_end)
            set_pipeline_stage(state, STAGE_REVISIT_TRAVEL)
            set_desire(state, DESIRE_REVISIT_MEMORY, subgoal=subgoal, focus=focus)
            state["revisit"] = {
                "frontier": selected_frontier,
                "target_frame": int(target_frame),
                "history_end": history_end,
                "rotate_count": 0,
            }
            set_nomap_action_sequence(session_id, revisit_actions)
            print(
                f"[DEBUG][NoMap][FrontierSearch] memory frontier -> revisit "
                f"target_frame={target_frame} actions={revisit_actions}"
            )
            return run_revisit_travel_step(memory, sub_memory, scene_answer, yes_no)

        prompt = build_nomap_frontier_search_prompt(
            target,
            format_nomap_memory_for_prompt(memory),
            selected_frontier,
            action_history=get_action_history(session_id),
        )
        with NOMAP_MODEL_INFER_LOCK:
            search_out = MODEL.infer(rgb, prompt)
        dir_answer = search_out.get("answer", "")
        print(
            f"[DEBUG][NoMap][FrontierSearch] selected={selected_frontier} "
            f"desire={state.get('desire')} raw={dir_answer}"
        )
        qloc = int(selected_frontier.get("qualitative_location", 0))
        fallback_action = "move_forward" if qloc == 0 else "turn_left" if qloc < 0 else "turn_right"
        action = execute_first_nomap_action(
            session_id,
            dir_answer,
            fallback=fallback_action,
            max_len=4,
            depth_provider=depth_provider,
            obstacle_avoidance_enabled=obligation_on,
        )
        save_nomap_space_memory(session_id, memory)
        return action, dir_label_for_stage(state), scene_answer, yes_no, dir_answer

    # --- Stage: navigation (execute intention queue first) ---
    if state.get("pipeline_stage") == STAGE_NAVIGATION:
        semantic_nav_state = state.get("semantic_nav") or {}
        semantic_nav_mode = semantic_nav_state.get("mode", NAV_ABLATION_BASELINE)
        if semantic_nav_mode != NAV_ABLATION_BASELINE:
            return run_semantic_navigation_step(semantic_nav_state)

        pending_action = pop_next_nomap_action(session_id)
        if pending_action:
            action = _execute_pending_nomap_action(
                session_id, pending_action, depth_provider, "stop", obligation_on
            )
            return action, "nomap_navigation_pending", "", "", ""

        vis_answer, yes_no = visibility_task()
        if yes_no == "yes":
            return run_navigation(vis_answer, yes_no)
        set_pipeline_stage(state, STAGE_SEARCH)

    # --- Belief update: scene understanding + space memory ---
    action_history = get_action_history(session_id)
    pre_merge_memory = get_nomap_space_memory(session_id)
    previous_action = action_history[-1] if action_history else ""
    scene_prompt = build_nomap_scene_understanding_prompt(target)
    with NOMAP_MODEL_INFER_LOCK:
        scene_out = MODEL.infer(rgb, scene_prompt)
    scene_answer = scene_out.get("answer", "")
    sub_memory = extract_nomap_json(scene_answer) or {}

    room_identity: Dict[str, Any] = {}
    if pre_merge_memory.get("current_room"):
        identity_prompt = build_nomap_room_identity_prompt(
            format_scene_understanding_context(
                pre_merge_memory,
                previous_action=previous_action,
            ),
            previous_action,
            sub_memory,
        )
        with NOMAP_MODEL_INFER_LOCK:
            identity_out = MODEL.infer(rgb, identity_prompt)
        raw_identity = identity_out.get("answer", "")
        room_identity = extract_nomap_json(raw_identity) or {"raw_answer": raw_identity}
        resolved_room_id = room_identity.get("resolved_room_id")
        if resolved_room_id not in (pre_merge_memory.get("rooms") or {}):
            room_identity["resolved_room_id"] = None
            resolved_room_id = None
        print(f"[DEBUG][NoMap][RoomIdentity] {room_identity}")
    else:
        resolved_room_id = None

    def room_matcher(candidate_image: str, current_image: np.ndarray) -> bool:
        prompt = build_nomap_room_match_prompt()
        with NOMAP_MODEL_INFER_LOCK:
            result = MODEL.infer([candidate_image, current_image], prompt)
        answer = result.get("answer", "")
        matched = normalize_nomap_room_match_answer(answer) == "yes"
        print(f"[DEBUG][NoMap][RoomMatch] {candidate_image} -> {matched}: {answer}")
        return matched

    force_new_room = bool(state.pop("pending_force_new_room", False))

    def merge_memory_task() -> Dict[str, Any]:
        action_history = get_action_history(session_id)
        return merge_nomap_space_memory(
            session_id,
            sub_memory,
            frame_idx,
            current_image=rgb,
            room_matcher=room_matcher,
            force_new_room=force_new_room,
            previous_action=action_history[-1] if action_history else "",
            resolved_room_id=resolved_room_id,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        memory_future = executor.submit(merge_memory_task)
        visibility_future = executor.submit(visibility_task)
        memory = memory_future.result()
        vis_answer, yes_no = visibility_future.result()

    save_nomap_frame_memory_debug(
        session_id,
        frame_idx,
        scene_answer,
        sub_memory,
        memory,
        room_identity=room_identity,
    )

    update_belief_from_memory(state, memory, sub_memory)
    state["target_visible"] = 1 if yes_no == "yes" else 0
    state.setdefault("belief", {})["target_visible"] = yes_no == "yes"
    sync_legacy_stage_fields(state)

    print(
        f"[DEBUG][NoMap][BOID] frame={frame_idx} stage={state.get('pipeline_stage')} "
        f"desire={state.get('desire')} intention={state.get('intention')} "
        f"visibility={yes_no}"
    )

    if yes_no == "yes":
        return run_navigation(vis_answer, yes_no, scene_answer=scene_answer)

    # --- Revisit travel: belief update already happened above, so backwards
    # frames still contribute visibility checks and space-memory updates.
    if state.get("pipeline_stage") == STAGE_REVISIT_TRAVEL:
        return run_revisit_travel_step(memory, sub_memory, scene_answer, yes_no)

    # --- Initialization (obligation: safe rotation only) ---
    if state.get("pipeline_stage") == STAGE_INITIALIZATION:
        turns = int(state.get("init_turns", 0))
        if turns < NOMAP_INIT_TURNS:
            state["init_turns"] = turns + 1
            action = "turn_right"
            append_action_history(session_id, action)
            return action, "nomap_initialization", scene_answer, yes_no, ""
        set_pipeline_stage(state, STAGE_SEARCH)
        set_desire(state, "explore_room", subgoal="initial scan complete", focus="current room")

    # --- Intention queue (search leftovers) ---
    pending_action = pop_next_nomap_action(session_id)
    if pending_action:
        action = _execute_pending_nomap_action(
            session_id, pending_action, depth_provider, "turn_right", obligation_on
        )
        return action, "nomap_search_pending", scene_answer, yes_no, ""

    return run_boid_search_step(memory, sub_memory, scene_answer, yes_no)




def format_action_description(action: str) -> Optional[str]:
    mapping = {
        "move_forward": "move forward 0.25 meter",
        "turn_left": "turn left 30 degrees",
        "turn_right": "turn right 30 degrees",
        "stop": "stop",
    }
    return mapping.get(action, action)


def default_policy(session_id: str, target: str, rgb: np.ndarray, MODEL) -> tuple[str, str, str, str, str]:
    """
    Default policy implementation for VLM-based navigation.

    Returns: (action, dir_label, vis_answer, yes_no, dir_answer)
    """
    # Check if there are pending actions in sequence
    pending_action = pop_next_action(session_id)
    if pending_action:
        action = pending_action.get("action", "stop")
        dir_label = "pending"
        vis_answer = ""
        yes_no = ""
        dir_answer = ""
    else:
        # 2. visibility check using VLM
        vis_prompt = build_visibility_prompt(target)
        vis_out = MODEL.infer(rgb, vis_prompt)
        vis_answer = vis_out.get("answer", "")
        yes_no = normalize_yes_no(vis_answer)
        visible = yes_no == "yes"

        # 3. get action sequence based on visibility
        if visible:
            # target is visible: get action sequence to approach target
            dir_prompt = build_navigation_prompt(target)
            print(f"[DEBUG] Nav promt start: visibility: {vis_answer}")
        else:
            # target not visible: get action sequence for search
            dir_prompt = build_search_direction_prompt(target, action_history=get_action_history(session_id))
            print(f"[DEBUG] Search promt start: visibility: {vis_answer}")
        
        dir_out = MODEL.infer(rgb, dir_prompt)
        dir_answer = dir_out.get("answer", "")
        print(f"[DEBUG] Raw VLM answer: {dir_answer}")
        
        # Extract action queue
        action_sequence = build_agent_action_queue(dir_answer)
        print(f"[DEBUG] Action sequence: {action_sequence}")
        
        if visible:
            # For visible case, add stop at the end
            action_sequence.append({"action": "stop"})

        if action_sequence:
            # Store the sequence and execute first action
            set_action_sequence(session_id, action_sequence[1:])  # Store remaining after first
            action = action_sequence[0].get("action", "turn_right")
        else:
            # Fallback if no sequence extracted
            action = "turn_right"
        append_action_history(session_id, action)
        dir_label = "sequence"

    return action, dir_label, vis_answer, yes_no, dir_answer


def search_adaptive_policy(session_id: str, target: str, rgb: np.ndarray, MODEL) -> tuple[str, str, str, str, str]:
    """
    Search-adaptive policy: if target not visible, perform visibility check before each pending search action.

    - If visible: switch immediately to direction prompt and navigate to stop.
    - If not visible: use search prompt and execute the next search action.
    - If there are pending search actions, visibility is checked before executing them.
    """
    if session_id not in SESSION_STATE:
        SESSION_STATE[session_id] = {"target_visible": 0}

    state = SESSION_STATE[session_id]
    target_visible = state.get("target_visible", 0)

    # If target is already found and we are executing direction actions, run them without visibility check.
    if target_visible == 1:
        pending_action = pop_next_action(session_id)
        if pending_action:
            action = pending_action.get("action", "stop")
            append_action_history(session_id, action)
            return action, "direction", "", "", ""
        # Direction sequence finished; reset visibility flag for future interaction.
        state["target_visible"] = 0
        target_visible = 0

    # If target is not yet visible, always check current frame before executing search actions.
    vis_prompt = build_visibility_prompt(target)
    vis_out = MODEL.infer(rgb, vis_prompt)
    vis_answer = vis_out.get("answer", "")
    yes_no = normalize_yes_no(vis_answer)
    visible = yes_no == "yes"
    print(f"[DEBUG] visibility: {vis_answer}")

    if visible:
        state["target_visible"] = 1
        dir_prompt = build_navigation_prompt(target)
        dir_out = MODEL.infer(rgb, dir_prompt)
        dir_answer = dir_out.get("answer", "")
        print(f"[DEBUG] Raw VLM answer: {dir_answer}")

        action_sequence = build_agent_action_queue(dir_answer)
        action_sequence.append({"action": "stop"})

        if action_sequence:
            set_action_sequence(session_id, action_sequence[1:])
            action = action_sequence[0].get("action", "stop")
        else:
            action = "stop"
        append_action_history(session_id, action)
        return action, "direction", vis_answer, yes_no, dir_answer

    # Target still not visible, remain in search mode.
    pending_action = pop_next_action(session_id)
    if pending_action:
        action = pending_action.get("action", "stop")
        append_action_history(session_id, action)
        return action, "search", vis_answer, yes_no, ""

    search_prompt = build_search_direction_prompt(target, action_history=get_action_history(session_id))
    search_out = MODEL.infer(rgb, search_prompt)
    dir_answer = search_out.get("answer", "")
    print(f"[DEBUG] Raw VLM answer: {dir_answer}")
    action_sequence = build_agent_action_queue(dir_answer)
    if action_sequence:
        set_action_sequence(session_id, action_sequence[1:])
        action = action_sequence[0].get("action", "turn_right")
    else:
        action = "turn_right"
    append_action_history(session_id, action)

    return action, "search", vis_answer, yes_no, dir_answer


def scene_graph_policy(session_id: str, target: str, rgb: np.ndarray, MODEL) -> tuple[str, str, str, str, str]:
    """
    Search-adaptive policy with scene graph generation: if target not visible, perform visibility check with scene graph generation before each pending search action.

    - If visible: switch immediately to direction prompt and navigate to stop.
    - If not visible: use search prompt and execute the next search action.
    - If there are pending search actions, visibility is checked before executing them.
    """
    if session_id not in SESSION_STATE:
        SESSION_STATE[session_id] = {"target_visible": 0}

    state = SESSION_STATE[session_id]
    target_visible = state.get("target_visible", 0)


    # If target is already found and we are executing direction actions, run them without visibility check.
    if target_visible == 1:
        pending_action = pop_next_action(session_id)
        if pending_action:
            action = pending_action.get("action", "stop")
            append_action_history(session_id, action)
            return action, "direction", "", "", ""
        # Direction sequence finished; reset visibility flag for future interaction.
        state["target_visible"] = 0
        target_visible = 0

    # If target is not yet visible, always check current frame before executing search actions.

    # SG optional: before visibility check, run scene graph generation to update global memory with input image.

    sg_prompt = build_scene_graph_prompt(target)
    sg_out = MODEL.infer(rgb, sg_prompt)
    sg_answer = sg_out.get("answer", "")
        # --- Save raw VLM response for debugging ---
    debug_dir = "vlm_debug"  # you can change the folder
    os.makedirs(debug_dir, exist_ok=True)

    timestamp = int(time() * 1000)
    filename = f"{debug_dir}/scene_graph_response_{session_id}_{timestamp}.txt"

    with open(filename, "w", encoding="utf-8") as f:#        f.write(sg_answer or "")

        print(f"[DEBUG] Scene graph raw response saved to {filename}")

    print(f"[DEBUG] Scene graph VLM response: {sg_answer if sg_answer else 'None'}")

    local_scene_graph = extract_scene_graph_from_response(sg_answer)
    
    # Get action history for merging
    action_history = get_action_history(session_id)
    
    # Update global scene graph with new observation
    if local_scene_graph:
        update_scene_graph(session_id, local_scene_graph, action_history)
        print(f"[DEBUG] Updated scene graph from current observation for session {session_id}")
        print(f"[DEBUG] Scene graph now has {len(local_scene_graph.nodes)} nodes and {len(local_scene_graph.edges)} edges")
    else:
        print(f"[WARN] Failed to extract scene graph from VLM response for session {session_id}")


    vis_prompt = build_visibility_prompt(target)
    vis_out = MODEL.infer(rgb, vis_prompt)
    vis_answer = vis_out.get("answer", "")

    print(f"[DEBUG] VIS Raw Answer: {vis_answer}")

    yes_no = normalize_yes_no(vis_answer) if vis_answer else "no"
    visible = yes_no == "yes"
    print(f"[DEBUG] visibility: {visible}")

    if visible:
        state["target_visible"] = 1
        dir_prompt = build_navigation_prompt(target)
        dir_out = MODEL.infer(rgb, dir_prompt)
        dir_answer = dir_out.get("answer", "")
        print(f"[DEBUG] Raw VLM answer: {dir_answer}")

        action_sequence = build_agent_action_queue(dir_answer)
        action_sequence.append({"action": "stop"})

        if action_sequence:
            set_action_sequence(session_id, action_sequence[1:])
            action = action_sequence[0].get("action", "stop")
        else:
            action = "stop"
        append_action_history(session_id, action)
        return action, "direction", vis_answer, yes_no, dir_answer

    # Target still not visible, remain in search mode.
    pending_action = pop_next_action(session_id)
    if pending_action:
        action = pending_action.get("action", "stop")
        append_action_history(session_id, action)
        return action, "search", vis_answer, yes_no, ""

    global_scene_graph = get_scene_graph(session_id)
    if global_scene_graph:
        print(
            f"[DEBUG] Using global scene graph context with "
            f"{len(global_scene_graph.nodes)} nodes and {len(global_scene_graph.edges)} edges"
        )
    else:
        print(f"[DEBUG] No global scene graph context available for session {session_id}")

    search_prompt = build_search_direction_prompt(
        target,
        action_history=get_action_history(session_id),
        global_scene_graph=global_scene_graph,
    )
    search_out = MODEL.infer(rgb, search_prompt)
    dir_answer = search_out.get("answer", "")
    print(f"[DEBUG] Raw VLM answer: {dir_answer}")
    action_sequence = build_agent_action_queue(dir_answer)
    if action_sequence:
        set_action_sequence(session_id, action_sequence[1:])
        action = action_sequence[0].get("action", "turn_right")
    else:
        action = "turn_right"
    append_action_history(session_id, action)

    return action, "search", vis_answer, yes_no, dir_answer


def sgg_policy(session_id: str, target: str, rgb: np.ndarray, MODEL):
    """
    Minimal test version:
    Only tests SGG prompt → MLLM → parser → scene graph memory update.
    No navigation logic.
    """

    # -------------------------
    # init session state
    # -------------------------
    if session_id not in SESSION_STATE:
        SESSION_STATE[session_id] = {"scene_graph_frame_idx": 0}

    state = SESSION_STATE[session_id]
    frame_idx = state.get("scene_graph_frame_idx", 0) + 1
    state["scene_graph_frame_idx"] = frame_idx

    # -------------------------
    # build SGG prompt
    # -------------------------
    prompt = sgg_prompt(target)

    # -------------------------
    # run model
    # -------------------------
    out = MODEL.infer(rgb, prompt)
    raw_answer = out.get("answer", "")

    print("\n========== RAW MLLM OUTPUT ==========")
    print(raw_answer)
    print("=====================================\n")

    # -------------------------
    # parse scene graph + visibility
    # -------------------------
    scene_graph_str = parse_scene_graph_and_visibility(raw_answer)

    print("\n========== PARSED SCENE GRAPH ==========")
    print(scene_graph_str)
    print("========================================\n")

    # -------------------------
    # merge into global memory
    # -------------------------
    if scene_graph_str:
        merge_current_scene_graph_to_global(
            session_id,
            scene_graph_str,
            frame_idx
        )

    # -------------------------
    # debug: print global graph
    # -------------------------
    global_graph = get_scene_graph(session_id)

    print("\n========== GLOBAL SCENE GRAPH ==========")
    print(global_graph)
    print("========================================\n")

    # -------------------------
    # return minimal debug info
    # -------------------------
    return scene_graph_str, global_graph
