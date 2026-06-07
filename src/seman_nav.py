from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from src.nomap_config import get_nomap_config_value


NAV_ABLATION_BASELINE = "baseline"
NAV_ABLATION_WAYPOINT_CHECK = "waypoint_check"
NAV_ABLATION_STEP_CHECK = "step_check"
NAV_ABLATION_STEP_CHECK_NO_REPLAN = "step_check_no_replan"
NAV_ABLATION_REPLAN_CHECK = "replan_check"
VALID_NAV_ABLATION_MODES = {
    NAV_ABLATION_BASELINE,
    NAV_ABLATION_WAYPOINT_CHECK,
    NAV_ABLATION_STEP_CHECK,
    NAV_ABLATION_STEP_CHECK_NO_REPLAN,
    NAV_ABLATION_REPLAN_CHECK,
}


@dataclass(frozen=True)
class NavStage:
    waypoint: str
    reached_if: str
    metric_plan: List[Tuple[str, float]]
    actions: List[str]


def build_navigation_semantic_metric_prompt(target: str) -> str:
    target = target.strip().lower()

    return (
        f"Role: You are an expert robot navigation system.\n\n"

        f"Inputs:\n"
        f"- RGB image\n"
        f"- Depth image\n\n"

        f"Target:\n"
        f"'{target}' is visible in the RGB image.\n\n"

        f"Task:\n"
        f"Generate the simplest possible navigation plan that reaches the target safely.\n"
        f"Use RGB for semantic scene understanding.\n"
        f"Use Depth for distance estimation and obstacle clearance.\n\n"

        f"Instructions:\n"
        f"1. Identify major scene structures and obstacles using image coordinates only.\n"
        f"   Image-left means the agent's left. Image-right means the agent's right.\n"
        f"   Do not infer left/right from room layout, object names, or remembered context.\n"
        f"2. Generate explicit micro-steps. Each STEP must contain exactly one action type: either one TURN_LEFT, one TURN_RIGHT, or one MOVE_FORWARD.\n"
        f"3. Prefer target-facing waypoints over side landmarks. Use landmarks only to describe what should be visible after the action.\n"
        f"4. Stop the plan when the robot should be within 1 meter of the target.\n\n"
        f"5. Because the target is already visible, plan toward the target in the current image. Do not make a doorway or another room the first waypoint unless the target is visibly behind that doorway.\n\n"

        f"Output Format:\n\n"
        f"The example below assumes the target is on image-left. If the target is on image-right, use TURN_RIGHT instead of TURN_LEFT.\n\n"

        f"SCENE_ANALYSIS:\n"
        f"- Target image position: left | center | right | lower-left | lower-center | lower-right, plus nearby landmarks using image-left/right wording\n"
        f"- Door/opening image position: left | center | right | none\n"
        f"- Important landmarks: list each with image-left/right/center relation\n"
        f"- Obstacles and traversable floor: describe the free path in front of the agent\n\n"

        f"STEP 1:\n"
        f"WAYPOINT_ID: W1\n"
        f"WAYPOINT: face to {target}\n"
        f"REACHED_IF: {target} is centered or directly in front of me, and the floor path toward it looks traversable\n"
        f"ACTIONS:\n"
        f"- TURN_LEFT 30\n\n"

        f"STEP 2:\n"
        f"WAYPOINT_ID: W2\n"
        f"WAYPOINT: {target} is closer in front of me\n"
        f"REACHED_IF: {target} remains centered or directly in front of me and appears closer, with clear floor ahead\n"
        f"ACTIONS:\n"
        f"- MOVE_FORWARD 0.25\n\n"

        f"STEP 3:\n"
        f"WAYPOINT_ID: W3\n"
        f"WAYPOINT: face to {target}\n"
        f"REACHED_IF: {target} is centered or directly in front of me\n"
        f"ACTIONS:\n"
        f"- TURN_LEFT 30\n\n"

        f"STEP 4:\n"
        f"WAYPOINT_ID: W4\n"
        f"WAYPOINT: {target} is right in front of me\n"
        f"REACHED_IF: {target} is in the current image, centered, and within about 1 meter by depth\n"
        f"ACTIONS:\n"
        f"- MOVE_FORWARD 0.25\n\n"

        f"Rules:\n"
        f"- Use RGB image for semantic reasoning.\n"
        f"- Use depth image for all distance estimates.\n"        
        f"- Keep plan collision-free.\n"
        f"- Output 1 to 6 STEP blocks.\n"
        f"- Every STEP must contain WAYPOINT_ID, WAYPOINT, REACHED_IF, and ACTIONS.\n" 
        f"- REACHED_IF should predict the image when the waypoint is reached, e.g. 'X is centered/directly in front of me' or 'Current image shows I'm in a living room.\n"
        f"- For turning, include traversable in REACHED_IF. This traversability is judged from RGB/depth by the waypoint check prompt.\n"
        f"- Choose turn direction based only on target image position: target on image-left -> TURN_LEFT; target on image-right -> TURN_RIGHT.\n"
        f"- If a door/opening is on image-right, a doorway-facing turn must be TURN_RIGHT; if it is on image-left, it must be TURN_LEFT.\n"
        f"- Never say an object is to the left/right of a landmark unless that relation is visible in the RGB image.\n"
        f"- Use the fewest steps that are safe. Avoid doorway/kitchen counter/table/staircase waypoints unless they are directly on the visible path to the target.\n"
    )


def build_target_within_1m_prompt(target: str) -> str:
    target = target.strip().lower()
    return (
        "You are estimating the target distance for navigation completion.\n"
        f"Target: {target}\n"
        "Inputs: current RGB image and depth image.\n\n"
        "Task:\n"
        "1. Locate the target object in the RGB image.\n"
        "2. Use the depth image values at the corresponding target pixels/region.\n"
        "3. Estimate the average distance from the agent to the target in meters.\n\n"
        "Output exactly:\n"
        "TARGET_DISTANCE_M: number | unknown\n"
        "REASONING: one short phrase\n\n"
        "Rules:\n"
        "- Do not decide whether to stop.\n"
        "- Do not output yes/no for completion.\n"
        "- If the target pixels or depth values are unclear, output TARGET_DISTANCE_M: unknown.\n"
        "- Use meters, for example TARGET_DISTANCE_M: 0.82.\n"
    )


def parse_metric_plan(answer: str):

    pattern = re.compile(
        r"(TURN_LEFT|TURN_RIGHT|MOVE_FORWARD)"
        r"\s*[:\-]?\s*"
        r"([-+]?\d*\.?\d+)",
        re.IGNORECASE,
    )

    plan = []

    for action, value in pattern.findall(answer):

        plan.append(
            (
                action.upper(),
                float(value),
            )
        )

    return plan

def metric_plan_to_actions(
    metric_plan,
    turn_step_deg=30,
    move_step_m=0.25,
):
    actions = []

    for cmd, value in metric_plan:

        if cmd == "TURN_LEFT":

            n = max(
                1,
                int(round(value / turn_step_deg))
            )

            actions.extend(
                ["turn_left"] * n
            )

        elif cmd == "TURN_RIGHT":

            n = max(
                1,
                int(round(value / turn_step_deg))
            )

            actions.extend(
                ["turn_right"] * n
            )

        elif cmd == "MOVE_FORWARD":

            n = max(
                1,
                int(round(value / move_step_m))
            )

            actions.extend(
                ["move_forward"] * n
            )

    return actions


def get_nav_ablation_mode() -> str:
    mode = os.environ.get(
        "NOMAP_NAV_ABLATION",
        str(get_nomap_config_value("navigation", "nav_ablation", NAV_ABLATION_BASELINE)),
    ).strip().lower()
    if mode not in VALID_NAV_ABLATION_MODES:
        print(f"[WARN][NoMap][Nav] unknown nav ablation mode={mode!r}; using baseline")
        return NAV_ABLATION_BASELINE
    return mode


def parse_navigation_steps(answer: str, turn_step_deg: int = 30, move_step_m: float = 0.25) -> List[NavStage]:
    if not answer:
        return []

    step_matches = list(re.finditer(r"^\s*STEP\s+\d+\s*:", answer, flags=re.IGNORECASE | re.MULTILINE))
    stages: List[NavStage] = []
    for idx, match in enumerate(step_matches):
        start = match.end()
        end = step_matches[idx + 1].start() if idx + 1 < len(step_matches) else len(answer)
        block = answer[start:end].strip()
        waypoint = _field_value(block, "waypoint")
        reached_if = _field_value(block, "reached_if")
        actions_section = _extract_section(block, "ACTIONS", stop_headers=("STEP", "WAYPOINT_ID", "WAYPOINT", "REACHED_IF", "Rules"))
        metric_plan = parse_metric_plan(actions_section or block)
        if waypoint or metric_plan:
            waypoint = waypoint or f"waypoint_{idx + 1}"
            split_chunks = _split_mixed_action_plan(metric_plan)
            for split_idx, chunk in enumerate(split_chunks):
                split_waypoint = waypoint
                split_reached_if = reached_if
                if len(split_chunks) > 1:
                    action_kind = chunk[0][0] if chunk else ""
                    if action_kind in {"TURN_LEFT", "TURN_RIGHT"} and not waypoint.lower().startswith("face to"):
                        split_waypoint = f"face to {waypoint}"
                        split_reached_if = reached_if or f"{waypoint} is centered or directly in front of me"
                    elif action_kind == "MOVE_FORWARD":
                        split_waypoint = waypoint
                stages.append(
                    NavStage(
                        waypoint=split_waypoint,
                        reached_if=split_reached_if,
                        metric_plan=chunk,
                        actions=metric_plan_to_actions(chunk, turn_step_deg=turn_step_deg, move_step_m=move_step_m),
                    )
                )
    return stages


def parse_semantic_waypoints(answer: str) -> List[str]:
    step_stages = parse_navigation_steps(answer)
    if step_stages:
        return [stage.waypoint for stage in step_stages]

    if not answer:
        return []

    section = _extract_section(answer, "SEMANTIC_WAYPOINTS", stop_headers=("METRIC_PLAN", "Rules", "SCENE_ANALYSIS"))
    if not section:
        return []

    waypoints: List[str] = []
    for line in section.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^\s*(?:[-*]|\d+[\).\:-])\s*", "", line).strip()
        line = re.sub(r"\s*\([^)]*\)\s*$", "", line).strip()
        if line and line != "...":
            waypoints.append(line)
    return waypoints


def split_metric_plan_by_waypoints(
    metric_plan: Sequence[Tuple[str, float]],
    waypoints: Sequence[str],
    turn_step_deg: int = 30,
    move_step_m: float = 0.25,
) -> List[NavStage]:
    if isinstance(metric_plan, str):
        step_stages = parse_navigation_steps(metric_plan, turn_step_deg=turn_step_deg, move_step_m=move_step_m)
        if step_stages:
            return step_stages

    plan = list(metric_plan)
    wp_list = [wp for wp in waypoints if str(wp).strip()]
    if not wp_list:
        wp_list = [f"waypoint_{idx + 1}" for idx in range(max(1, len(_chunk_metric_plan(plan))))]

    chunks = _chunk_metric_plan(plan)
    if not chunks:
        chunks = [[] for _ in wp_list]

    if len(chunks) > len(wp_list):
        head = chunks[: len(wp_list) - 1]
        tail: List[Tuple[str, float]] = []
        for chunk in chunks[len(wp_list) - 1 :]:
            tail.extend(chunk)
        chunks = head + [tail]
    elif len(chunks) < len(wp_list):
        chunks = chunks + [[] for _ in range(len(wp_list) - len(chunks))]

    stages: List[NavStage] = []
    for waypoint, chunk in zip(wp_list, chunks):
        stages.append(
            NavStage(
                waypoint=waypoint,
                reached_if="",
                metric_plan=list(chunk),
                actions=metric_plan_to_actions(chunk, turn_step_deg=turn_step_deg, move_step_m=move_step_m),
            )
        )
    return stages


def build_waypoint_reached_prompt(
    target: str,
    waypoint: str,
    reached_if: str = "",
    replan_check: bool = False,
) -> str:
    target = str(target or "").strip().lower()
    waypoint = str(waypoint or "semantic waypoint").strip().lower()
    reached_if = str(reached_if or "the current view satisfies the waypoint condition").strip().lower()
    if replan_check:
        return (
            "You are checking a closed-loop semantic navigation waypoint.\n"
            f"Final target: {target}\n"
            f"Expected waypoint just attempted: {waypoint}\n\n"
            f"Waypoint reached condition: {reached_if}\n\n"
            "Use only the current RGB image and depth image. Do not request extra movement for confirmation.\n"
            "Output exactly:\n"
            "REACHED: yes | no\n"
            "CONTINUE_OLD_PLAN: yes | no\n"
            "REPLAN_REASON: one short phrase\n\n"
            "Rules:\n"
            "- REACHED=yes only if the agent is at or immediately beside the waypoint, not merely seeing it far away.\n"
            "- CONTINUE_OLD_PLAN=yes only if the remaining old metric plan is still likely valid from the current pose.\n"
        )
    return (
        "You are checking a closed-loop semantic navigation waypoint.\n"
        f"Final target: {target}\n"
        f"Expected waypoint just attempted: {waypoint}\n\n"
        f"Waypoint reached condition: {reached_if}\n\n"
        "Use only the current RGB image and depth image. Do not request extra movement for confirmation.\n"
        "Output exactly:\n"
        "REACHED: yes | no\n"
        "REASONING: one short phrase\n\n"
        "Rules:\n"
        "- REACHED=yes only if the agent is at or immediately beside the waypoint, not merely seeing it far away.\n"
    )


def parse_waypoint_check(answer: str) -> Dict[str, str]:
    fields = {
        "reached": "no",
        "continue_old_plan": "yes",
        "reasoning": "",
        "replan_reason": "",
    }
    if not answer:
        return fields

    lower = answer.lower()
    reached = _field_value(lower, "reached")
    continue_old = _field_value(lower, "continue_old_plan")
    reasoning = _field_value(answer, "reasoning")
    replan_reason = _field_value(answer, "replan_reason")

    if reached:
        fields["reached"] = "yes" if "yes" in reached and "no" not in reached else "no"
    if continue_old:
        fields["continue_old_plan"] = "no" if "no" in continue_old and "yes" not in continue_old else "yes"
    if reasoning:
        fields["reasoning"] = reasoning.strip()
    if replan_reason:
        fields["replan_reason"] = replan_reason.strip()
    return fields


def _chunk_metric_plan(metric_plan: Sequence[Tuple[str, float]]) -> List[List[Tuple[str, float]]]:
    chunks: List[List[Tuple[str, float]]] = []
    current: List[Tuple[str, float]] = []
    for cmd, value in metric_plan:
        current.append((cmd, value))
        if str(cmd).upper() == "MOVE_FORWARD":
            chunks.append(current)
            current = []
    if current:
        if chunks:
            chunks[-1].extend(current)
        else:
            chunks.append(current)
    return chunks


def _split_mixed_action_plan(metric_plan: Sequence[Tuple[str, float]]) -> List[List[Tuple[str, float]]]:
    chunks: List[List[Tuple[str, float]]] = []
    current: List[Tuple[str, float]] = []
    current_cmd = ""
    for cmd, value in metric_plan:
        cmd = str(cmd).upper()
        if current and cmd != current_cmd:
            chunks.append(current)
            current = []
        current.append((cmd, value))
        current_cmd = cmd
    if current:
        chunks.append(current)
    return chunks


def _extract_section(answer: str, header: str, stop_headers: Sequence[str]) -> str:
    pattern = re.compile(rf"{re.escape(header)}\s*:\s*(.*)", flags=re.IGNORECASE | re.DOTALL)
    match = pattern.search(answer)
    if not match:
        return ""
    section = match.group(1)
    stop_positions = []
    for stop in stop_headers:
        stop_match = re.search(rf"\n\s*{re.escape(stop)}\s*:", section, flags=re.IGNORECASE)
        if stop_match:
            stop_positions.append(stop_match.start())
    if stop_positions:
        section = section[: min(stop_positions)]
    return section.strip()


def _field_value(answer: str, field: str) -> str:
    match = re.search(rf"{re.escape(field)}\s*:\s*([^\n]+)", answer, flags=re.IGNORECASE)
    return match.group(1).strip() if match else ""


def parse_target_distance_m(answer: str) -> Optional[float]:
    if not answer:
        return None
    lower = answer.lower()
    value = _field_value(lower, "target_distance_m")
    if value and "unknown" not in value:
        match = re.search(r"([-+]?\d*\.?\d+)", value)
        if match:
            return float(match.group(1))
    return None


def parse_target_within_1m(answer: str) -> Optional[float]:
    """Backward-compatible alias; returns estimated target distance in meters."""
    return parse_target_distance_m(answer)
