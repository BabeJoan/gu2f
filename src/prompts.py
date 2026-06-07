"""
prompts.py

prompt templates and normalization utilies for spatial QA.

this file contains:
    - a fixed set of direction labels.
    - simple builders for visibility and direction prompts.
    - normalizers to convert free-text model outputs into discrete labels.
"""

from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional
import json
import time
import re
from src.space_memory import SceneGraphNode, SceneGraphEdge, GlobalSceneGraph

from src.session_types import DirectionLabel

VALID_DIRECTIONS = [
    "left",
    "front_left",
    "front",
    "front_right",
    "right",
    "not-visible"
]

def build_visibility_prompt(target: str) -> str:
     """
     builds a strict yes/no visibility prompt for a given target object.
     """
     target = target.strip().lower()
     return (
         f"you are given an image from a first-person view. \n"
         f"Question: Is the {target} visible in the image?\n"
         #f"Use a confidence threshold of 0.6: answer 'yes' only if you are at least 0.6 confident that the target is visible; otherwise answer 'no'.\n"
         f"Answer with a strict 'yes' or 'no' only."
     )




def build_navigation_prompt(target: str) -> str:
    """
    Build an action-sequence prompt for the visible-target case with detailed path planning.

    The model should analyze target position, distance, required turns, obstacles, and plan a path
    that moves the agent to within 1 meter of the target, avoiding obstacles.
    """
    target = target.strip().lower()
    options = ", ".join(VALID_ACTIONS)

    return (
        f"Role: You are an expert robot navigation system.\n"
        f"Input: An egocentric RGB image (current viewpoint).\n"
        f"Target: The object '{target}' is visible in the image.\n"
        f"Goal: Plan a collision-free path to move within 1.0m of the '{target}'.\n\n"

        f"Allowed actions:\n"
        f"- {options}\n\n"

        f"Action Constraints:\n"
        f"- move_forward: 0.25m\n"
        f"- turn_left: 30 degrees\n"
        f"- turn_right: 30 degrees\n"
        f"- Max sequence length: 8 actions. Do NOT include 'stop'.\n\n"

        f"Spatial Reasoning Rules:\n"
        f"1. Image Center is 0 degrees. Objects to the left have negative bearing, right have positive.\n"
        f"2. Safety Margin: Maintain >0.3m clearance from obstacles (furniture, walls).\n"
        f"3. Path Selection: Prioritize the shortest path. If blocked, detail a detour.\n\n"

        f"Step-by-Step Analysis Task:\n"
        f"Step A: Locate '{target}' in the image. Estimate its distance and horizontal offset from the center.\n"
        f"Step B: Check the floor space. Identify any obstacles (e.g., chairs, tables) between you and the target.\n"
        f"Step C: Calculate actions. Determine how many turns to face it, and how many steps to reach <1.0m distance.\n\n"

        f"Output Template (Strictly follow this format):\n"
        f"THOUGHT:\n"
        f"- Target Localization: (Describe where the {target} is in pixels/relative position and estimated distance)\n"
        f"- Obstacle Scan: (List objects blocking the direct path)\n"
        f"- Navigation Strategy: (Explain why you chose this specific action sequence)\n"
        f"ACTION_SEQUENCE:\n"
        f"action_1, action_2, ..., action_N"
    )

# Basic prompt for action sequence
"""     return (
        f"you are given an image where the camera is the reference point.\n"
        f"The target object '{target}' is visible in the current image.\n"
        f"Plan a short action sequence to move the agent to within 1.0 meter of the target.\n"
        f"Action constraints:\n"
        f"- allowed actions: {options}\n"
        f"- move_forward moves 0.25 meters\n"
        f"- turn_left rotates 30 degrees left\n"
        f"- turn_right rotates 30 degrees right\n"
        f"- do not use any action outside the allowed set\n"
        f"- do not output stop\n"
        f"- output at most 8 actions\n"
        f"Output format (strict):\n"
        f"Action Sequence:\n"
        f"action_1, action_2, action_3"
    ) """ 



def _format_scene_graph_for_prompt(global_scene_graph=None) -> str:
    """
    Convert the accumulated scene graph into compact prompt context.
    Accepts a GlobalSceneGraph object or a pre-rendered string.
    """
    if not global_scene_graph:
        return "No accumulated scene graph is available yet."

    if isinstance(global_scene_graph, str):
        graph_text = global_scene_graph.strip()
        return graph_text if graph_text else "No accumulated scene graph is available yet."

    try:
        node_summary = global_scene_graph.serialize_for_prompt()
    except AttributeError:
        return str(global_scene_graph)

    lines = []
    if node_summary:
        lines.append("Observed objects:")
        lines.extend(f"- {line}" for line in node_summary.splitlines()[:20] if line.strip())

    edges = getattr(global_scene_graph, "edges", [])
    if edges:
        lines.append("Observed relationships:")
        for edge in edges[-20:]:
            from_label = getattr(getattr(edge, "from_node", None), "label", "unknown")
            to_label = getattr(getattr(edge, "to_node", None), "label", "unknown")
            relation = getattr(edge, "relation", "related_to")
            lines.append(f"- {from_label} {relation} {to_label}")

    return "\n".join(lines) if lines else "No objects have been observed yet."


def build_search_direction_prompt(target, action_history=None, global_scene_graph=None):
    target = target.strip().lower()
    options = ", ".join(VALID_ACTIONS)
    history_block = ""
    if action_history:
        recent_actions = action_history[-15:]
        history_text = "\n".join(f"- {action}" for action in recent_actions)
        history_block = (
            f"Previous executed actions (most recent 15):\n"
            f"{history_text}\n\n"
            f"Use this action history to understand which directions have already been explored and which directions remain to search.\n"
        )

    scene_graph_block = (
        f"Accumulated scene graph memory from previous/current observations:\n"
        f"{_format_scene_graph_for_prompt(global_scene_graph)}\n\n"
        f"Use this memory as persistent context about objects and spatial relationships already observed. "
        f"If the current image and scene graph disagree, prioritize the current image for immediate collision avoidance, "
        f"but use the scene graph to infer promising unexplored directions and likely target-object relationships.\n"
    )
    
    return (
        f"Choose a short action sequence from {options} based on the semantic information to search for the target object '{target}'.\n"
        f"Action definitions:\n"
        f"- move_forward: move forward 0.25m\n"
        f"- turn_left: rotate left 30 degrees\n"
        f"- turn_right: rotate right 30 degrees\n"
        f"{history_block}"
        f"{scene_graph_block}"
        f"Spatial reasoning:\n"
        f"Based on the image, reason about where '{target}' is most likely located:\n"
        f"Analyze the visible scene and identify:\n"
        f"- Objects: List all visible objects and furniture (e.g., sofa, table, door, window, wall, lamp, etc.)\n"
        f"- Spatial relationships: Describe where each object is located relative to the camera (left, front-left, front, front-right, right)\n"
        f"- Scene graph memory: Use accumulated observed objects/relationships to avoid repeatedly searching the same area and to infer likely target locations\n"
        f"- Room structure: Identify room type (living room, bedroom, kitchen, etc.) and layout features (doorways, corridors, open spaces)\n"
        f"- Consider typical locations for '{target}' in this type of room\n"
        f"- Analyze which directions have unexplored space or lead to other areas\n"
        f"- Consider spatial constraints (walls, furniture placement) that limit possible locations\n"
        f"- Think about common object relationships (e.g., TV near sofa, door leads to other rooms)\n"
        f"- Decide which part of the environment to search next and plan a path to there\n"
        f"- Calculate the required turns and forward movements to fullfill the planned path\n"
        f"- If there is no path in the current view, reason about which direction is most likely to lead to new views with unexplored space and turn to this direction\n"
        f"Rules:\n"
        f"- Estimate the distance and calculate the required steps.\n"
        f"- Use only allowed actions\n"
        f"- Do not output stop\n"
        f"- Output 1 to 5 actions\n"
        f"Output format (strict):\n"
        f"Provide your reasoning in the format:\n"
        f"Scene Understanding:[Describe the environment(room, objects,relationships) and reasoning the target location, ≤ 200 tokens]\n"
        f"Motion Planning: [Your planned motion to the part of the place you want to explore, or the direction to turn to have a clear view, consider the distance and rotation degrees,  ≤ 150 tokens]\n"
        f"Action Sequence: action_1, action_2, action_3"
    )
  
def normalize_yes_no(answer: str) -> Optional[Literal["yes", "no"]]:
    """
    Map a free-text answer to 'yes' or 'no' if possible, else None.
    """
    if answer is None:
        return None

    a = answer.strip().lower()
    if a.startswith("yes"):
        return "yes"
    if a.startswith("no"):
        return "no"
    return None



def extract_direction_block(answer: str) -> str | None:
    """
    Extract direction line from VLM output:

    Reasoning:
      ...
    Direction:
      right
    """

    if answer is None:
        return None

    text = answer.strip().lower()

    # match:
    # direction:
    # right
    match = re.search(r"direction\s*:\s*([a-z_\-]+)", text)
    if match:
        return match.group(1).strip()

    # fallback: last non-empty line
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        return lines[-1]

    return None

# Trial 3: output sequnce actions
VALID_ACTIONS = [
    "move_forward",
    "turn_left",
    "turn_right",
]


def normalize_visible_action_sequence(answer: str, max_len: int = 8) -> List[str]:
    """
    Parse raw model text into a normalized action list.

    Returns only actions in VALID_ACTIONS and truncates to max_len.
    """
    if answer is None:
        return []

    text = answer.strip().lower()
    match = re.search(r"action\s*sequence\s*:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    candidate = match.group(1).strip() if match else text

    # split by common separators while keeping robust free-form parsing
    tokens = re.split(r"[\n,;\|\[\]\(\)\-]+|\s+", candidate)
    actions: List[str] = []
    for token in tokens:
        token = token.strip().lower()
        if token in VALID_ACTIONS:
            actions.append(token)
        if len(actions) >= max_len:
            break
    return actions


def build_agent_action_queue(answer: str, max_len: int = 8) -> List[Dict[str, str]]:
    """
    Convert model output into Habitat agent-executable action dicts.

    Output format:
      [{"action": "turn_left"}, {"action": "move_forward"}, ...]
    """
    actions = normalize_visible_action_sequence(answer, max_len=max_len)
    return [{"action": action} for action in actions]


def build_nomap_scene_understanding_prompt(
    target: str,
    memory_context: str = "",
    action_history: Optional[List[str]] = None,
) -> str:
    return (
        f"You are the scene understanding module for a qualitative NoMap object navigation policy.\n"
        f"Analyze the egocentric RGB image in this order:\n"
        f"1. First determine the CURRENT ROOM: the physical space where the agent/camera is standing now.\n"
        f"2. Then determine whether there is any traversable semantic frontier from the current room into another/unexplored space.\n"
        f"3. Finally separate objects into current-room objects versus objects visible beyond each frontier.\n\n"
        f"Output only valid JSON with this schema:\n"
        f"{{\n"
        f'  "room_type": "current room type: living_room|bedroom|kitchen|bathroom|hallway|office|dining_room|unknown",\n'
        f'  "visible_objects": ["objects inside the current room only"],\n'
        f'  "frontiers": [{{\n'
        f'    "type": "doorway|hallway|opening|stairway|open_space",\n'
        f'    "qualitative_location": -1,\n'
        f'    "description": "semantic traversable boundary into unexplored space",\n'
        f'    "leads_to_room_type": "living_room|bedroom|kitchen|bathroom|hallway|office|dining_room|unknown",\n'
        f'    "visible_beyond_objects": ["objects visible beyond this frontier"]\n'
        f'  }}],\n'
        f'  "description": "one short phrase about the visible space"\n'
        f"}}\n"
        f"Rules:\n"
        f"- Describe the scene only; do not answer whether the target is visible.\n"
        f"- Use semantic object categories, not instance names.\n"
        f"- room_type must describe where the agent is standing now, not the room visible through a doorway/opening.\n"
        f"- If there is no frontier, put all clearly visible objects in visible_objects and output frontiers as an empty list.\n"
        f"- If there is a frontier, visible_objects must contain only objects on the agent/current-room side of that frontier.\n"
        f"- Objects seen through a doorway, hallway, opening, stairway, or distant connected space must go under that frontier's visible_beyond_objects, not visible_objects.\n"
        f"- Windows, outside views, closed doors, blocked doors, closets, and decorative doors are not useful; do not output them.\n"
        f"- Do not output a small closet, wardrobe niche, storage alcove, or tiny walk-in closet as a frontier if its contents are already visible from the current room; treat visible contents as current-room context.\n"
        f"- A frontier is only a traversable semantic exploration boundary: doorway, hallway, opening, stairway, or open floor leading "
        f"from explored current space into not-yet-explored space.\n"
        f"- qualitative_location must be -1 for image-left/front-left, 0 for image-center/front, and 1 for image-right/front-right.\n"
        f"- If a frontier reveals another room, put that other room type in leads_to_room_type.\n"
        f"- Do not include coordinates, poses, metric maps, or SLAM information.\n"
        f"- Output JSON only."
    )


def build_nomap_room_identity_prompt(
    memory_context: str,
    previous_action: str,
    perception: Dict[str, Any],
) -> str:
    perception_text = json.dumps(perception, ensure_ascii=False, indent=2)
    memory_context = str(memory_context or "No reliable room memory yet.").strip()
    previous_action = str(previous_action or "No previous action.").strip()
    return (
        f"You are the room identity resolver for a qualitative NoMap navigation policy.\n"
        f"Your job is only to decide which remembered room the CURRENT IMAGE belongs to.\n"
        f"Do not add, remove, or edit visible objects or frontiers.\n\n"
        f"Perception from the current image only:\n{perception_text}\n\n"
        f"Memory before this frame:\n{memory_context}\n\n"
        f"Previous executed action: {previous_action}\n\n"
        f"Decide whether the current image is still the same physical room or a genuinely new room.\n"
        f"A local view of different furniture is not enough to create a new room.\n"
        f"If the previous action was only a turn, the agent usually remains in the same room.\n\n"
        f"Output only valid JSON with this schema:\n"
        f"{{\n"
        f'  "resolved_room_id": "existing room id from memory, or null if unknown/new",\n'
        f'  "resolved_room_type": "living_room|bedroom|kitchen|bathroom|hallway|office|dining_room|unknown",\n'
        f'  "new_room": false,\n'
        f'  "confidence": "low|medium|high",\n'
        f'  "reason": "short reason based on action and room evidence"\n'
        f"}}\n"
        f"Rules:\n"
        f"- Only resolve room identity; never infer current visible objects or frontiers.\n"
        f"- Use resolved_room_id only if it appears in memory.\n"
        f"- Output JSON only."
    )


def build_nomap_frontier_search_prompt(
    target: str,
    memory_summary: Dict[str, Any],
    frontier: Dict[str, Any],
    action_history: Optional[List[str]] = None,
) -> str:
    target = target.strip().lower()
    memory_text = json.dumps(memory_summary, ensure_ascii=False, indent=2)
    frontier_text = json.dumps(frontier, ensure_ascii=False, indent=2)
    history_text = "\n".join(f"- {a}" for a in (action_history or [])[-12:]) or "No recent actions."
    options = ", ".join(VALID_ACTIONS)

    return (
        f"You are the Search module of a qualitative NoMap object navigation policy.\n"
        f"The final target '{target}' is not currently visible.\n"
        f"Search must explore semantic frontiers: traversable boundaries between explored and unexplored space.\n\n"
        f"Allowed atomic actions: {options}\n"
        f"- move_forward moves 0.25m\n"
        f"- turn_left rotates 30 degrees left\n"
        f"- turn_right rotates 30 degrees right\n\n"
        f"Compact space memory:\n{memory_text}\n\n"
        f"Selected frontier candidate:\n{frontier_text}\n\n"
        f"Recent action history:\n{history_text}\n\n"
        f"Task:\n"
        f"Plan a very short action sequence that makes progress toward the selected frontier and obtains a new view beyond it.\n"
        f"If qualitative_location is -1, turn_left. If it is 1, turn_right. If it is 0, prefer move_forward.\n"
        f"Use semantic information beyond the frontier to decide whether it is promising for finding '{target}'.\n"
        f"Do not inspect shelves, cabinets, or single furniture pieces unless they lie beyond the selected frontier.\n\n"
        f"Output format:\n"
        f"REASONING: concise qualitative reasoning, max 80 words\n"
        f"ACTION_SEQUENCE: action_1, action_2, action_3\n"
        f"Rules:\n"
        f"- Use only allowed actions.\n"
        f"- Output 1 to 4 actions.\n"
        f"- Do not output stop.\n"
        f"- Avoid alternating left/right patterns; make one alignment decision, then move_forward if safe and centered.\n"
    )


def build_nomap_search_prompt(
    target: str,
    space_memory: Dict[str, Any],
    action_history: Optional[List[str]] = None,
) -> str:
    target = target.strip().lower()
    memory_text = json.dumps(space_memory, ensure_ascii=False, indent=2)
    history_text = "\n".join(f"- {a}" for a in (action_history or [])[-20:]) or "No actions yet."
    options = ", ".join(VALID_ACTIONS)

    return (
        f"You are the Search module of a BOID-inspired NoMap object navigation policy.\n"
        f"The target '{target}' is not currently visible.\n"
        f"The policy uses semantic memory, commonsense reasoning, and qualitative decisions only.\n"
        f"Do not use metric maps, SLAM, coordinates, or global path planning.\n\n"
        f"Allowed atomic actions: {options}\n"
        f"- move_forward moves 0.25m\n"
        f"- turn_left rotates 30 degrees left\n"
        f"- turn_right rotates 30 degrees right\n\n"
        f"Space memory:\n{memory_text}\n\n"
        f"Action history:\n{history_text}\n\n"
        f"You should encourage the agent to explore using move_forward, because turning left or right only reveal the view but not move the agent positon. \n"
        f"Reason about the current room, likely places for '{target}', already searched areas, "
        f"and useful intermediate goals such as doorway, hallway, opening, or unexplored room.\n"
        f"Do not set SUBGOAL to inspect a single shelf/cabinet for multiple steps; furniture is not a room.\n"
        f"Select a dynamic desire, a subgoal, and a short closed-loop action sequence. \n"
        f"Keep the sequence short because the next observation will be re-evaluated immediately.\n\n"
        f"Output format:\n"
        f"CURRENT_DESIRE: find target | find doorway | leave room | explore hallway | explore room\n"
        f"REASONING: concise qualitative reasoning, max 120 words\n"
        f"SUBGOAL: semantic subgoal to pursue\n"
        f"ACTION_SEQUENCE: action_1, action_2, action_3\n"
        f"Rules:\n"
        f"- Use only allowed actions.\n"
        f"- Output 1 to 8 actions.\n"
        f"- Do not output stop."
    )


def build_nomap_search_decision_prompt(
    target: str,
    space_memory_text: str,
    action_history: Optional[List[str]] = None,
) -> str:
    target = target.strip().lower()
    history_text = "\n".join(f"- {a}" for a in (action_history or [])[-20:]) or "No actions yet."
    return (
        f"You are the Search Decision module of a qualitative NoMap navigation policy.\n"
        f"The final target '{target}' is not visible.\n"
        f"Use the natural-language memory to decide whether to keep exploring the current room "
        f"or to explore a previously remembered room or object.\n\n"
        f"Space memory:\n{space_memory_text}\n\n"
        f"Recent action history:\n{history_text}\n\n"
        f"If there are enough turning actions in history, you should encourage the agent to revisit the memory to explore other rooms or objects. \n"
        f"Output exactly this strict format:\n"
        f"SEARCH_MODE: explore_current | revisit_memory\n"
        f"REVISIT_TARGET_TYPE: none | room | object\n"
        f"REVISIT_TARGET: none | exact room id, room type, or object name from memory\n"
        f"REASONING: one sentence\n\n"
        f"Rules:\n"
        f"- Choose explore_current if the current room still has useful unsearched space.\n"
        f"- Choose revisit_memory if the target is more likely to be in other rooms or close to explored objects.\n"
        f"- For revisit_memory, REVISIT_TARGET_TYPE must be room or object and REVISIT_TARGET must not be none.\n"
    )


def parse_nomap_search_decision(answer: str) -> Dict[str, str]:
    fields = {
        "search_mode": "explore_current",
        "revisit_target_type": "none",
        "revisit_target": "none",
        "reasoning": "",
    }
    if not answer:
        return fields

    patterns = {
        "search_mode": r"search_mode\s*:\s*([^\n]+)",
        "revisit_target_type": r"revisit_target_type\s*:\s*([^\n]+)",
        "revisit_target": r"revisit_target\s*:\s*([^\n]+)",
        "reasoning": r"reasoning\s*:\s*([^\n]+)",
    }
    lower_answer = answer.lower()
    for key, pattern in patterns.items():
        match = re.search(pattern, lower_answer, flags=re.IGNORECASE)
        if match:
            fields[key] = match.group(1).strip()

    if "revisit" in fields["search_mode"]:
        fields["search_mode"] = "revisit_memory"
    else:
        fields["search_mode"] = "explore_current"

    if "room" in fields["revisit_target_type"]:
        fields["revisit_target_type"] = "room"
    elif "object" in fields["revisit_target_type"]:
        fields["revisit_target_type"] = "object"
    else:
        fields["revisit_target_type"] = "none"

    fields["revisit_target"] = fields["revisit_target"].strip(" .`'\"")
    if not fields["revisit_target"]:
        fields["revisit_target"] = "none"
    return fields


def parse_nomap_search_plan(answer: str) -> Dict[str, str]:
    """Parse build_nomap_search_prompt output (desire, subgoal, action sequence)."""
    fields = {
        "current_desire": "explore_room",
        "subgoal": "",
        "reasoning": "",
        "action_sequence_raw": "",
    }
    if not answer:
        return fields

    patterns = {
        "current_desire": r"current_desire\s*:\s*([^\n]+)",
        "subgoal": r"subgoal\s*:\s*([^\n]+)",
        "reasoning": r"reasoning\s*:\s*([^\n]+)",
        "action_sequence_raw": r"action\s*sequence\s*:\s*(.+)",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, answer, flags=re.IGNORECASE | re.DOTALL)
        if match:
            fields[key] = match.group(1).strip()

    desire = fields["current_desire"].lower()
    if "door" in desire or "doorway" in desire:
        fields["current_desire"] = "find_doorway"
    elif "leave" in desire:
        fields["current_desire"] = "leave_room"
    elif "hall" in desire:
        fields["current_desire"] = "explore_hallway"
    elif "revisit" in desire:
        fields["current_desire"] = "revisit_memory"
    elif "cross" in desire or "through" in desire:
        fields["current_desire"] = "cross_door"
    elif "explore" in desire:
        fields["current_desire"] = "explore_room"
    elif "target" in desire or "find" in desire:
        fields["current_desire"] = "find_target"
    else:
        fields["current_desire"] = "explore_room"
    return fields


def build_nomap_door_step_prompt(target: str, door_description: str, phase: str = "align") -> str:
    target = target.strip().lower()
    desc = str(door_description or "doorway").strip().lower()
    phase = str(phase or "align").strip().lower()
    options = "turn_left, turn_right"
    if phase == "advance":
        options = "turn_left, turn_right, move_forward"
    return (
        f"You are executing one step of closed-loop doorway navigation.\n"
        f"Final target: {target}\n"
        f"Doorway of interest: {desc}\n"
        f"Phase: {phase}\n"
        f"Allowed SINGLE_ACTION: one of {options}\n\n"
        f"Output exactly:\n"
        f"DOOR_CENTERED: yes | no\n"
        f"DOOR_TRAVERSABLE: yes | no\n"
        f"SINGLE_ACTION: turn_left | turn_right | move_forward\n"
        f"REASONING: one short phrase\n\n"
        f"Rules:\n"
        f"- Output only ONE action for this step.\n"
        f"- move_forward only if the traversable doorway is centered and the path looks clear.\n"
        f"- If the doorway is not visible, output DOOR_CENTERED: no and turn to search for it.\n"
    )


def parse_nomap_door_step_answer(answer: str) -> Dict[str, str]:
    fields = {
        "door_centered": "no",
        "door_traversable": "yes",
        "single_action": "turn_right",
        "reasoning": "",
    }
    if not answer:
        return fields
    patterns = {
        "door_centered": r"door_centered\s*:\s*([^\n]+)",
        "door_traversable": r"door_traversable\s*:\s*([^\n]+)",
        "single_action": r"single_action\s*:\s*([^\n]+)",
        "reasoning": r"reasoning\s*:\s*([^\n]+)",
    }
    lower = answer.lower()
    for key, pattern in patterns.items():
        match = re.search(pattern, lower, flags=re.IGNORECASE)
        if match:
            fields[key] = match.group(1).strip()
    action = fields["single_action"].replace(" ", "_")
    if action in VALID_ACTIONS:
        fields["single_action"] = action
    elif "left" in action:
        fields["single_action"] = "turn_left"
    elif "right" in action:
        fields["single_action"] = "turn_right"
    elif "forward" in action:
        fields["single_action"] = "move_forward"
    if "yes" in fields["door_centered"]:
        fields["door_centered"] = "yes"
    else:
        fields["door_centered"] = "no"
    if "no" in fields.get("door_traversable", "") and "yes" not in fields.get("door_traversable", ""):
        fields["door_traversable"] = "no"
    else:
        fields["door_traversable"] = "yes"
    return fields


def build_nomap_cross_door_success_prompt(from_room_type: str, door_description: str) -> str:
    from_room_type = str(from_room_type or "unknown").strip().lower()
    desc = str(door_description or "doorway").strip().lower()
    return (
        f"You are verifying whether the agent successfully walked through a doorway.\n"
        f"The agent came from a {from_room_type} and attempted to pass through: {desc}.\n"
        f"Question: Does the current view show a genuinely NEW space beyond that doorway "
        f"(hallway, different room, or clearly new area), not a close-up of furniture?\n"
        f"Answer with strict 'yes' or 'no' only."
    )


def build_nomap_cross_door_prompt(target: str, door_bearing: str, door_description: str) -> str:
    """Deprecated batch macro prompt; kept for compatibility."""
    return build_nomap_door_step_prompt(target, door_description, phase="align")


def build_nomap_revisit_check_prompt(target_type: str, target_name: str) -> str:
    target_type = str(target_type or "object").strip().lower()
    target_name = str(target_name or "").strip().lower()
    return (
        f"You are checking whether a navigation revisit succeeded.\n"
        f"Question: Is the remembered {target_type} '{target_name}' visible or clearly identifiable in the current image?\n"
        f"Answer with a strict 'yes' or 'no' only."
    )


def build_nomap_explore_surroundings_prompt(
    target: str,
    focus: str,
    action_history: Optional[List[str]] = None,
) -> str:
    target = target.strip().lower()
    focus = str(focus or "current room").strip().lower()
    history_text = "\n".join(f"- {a}" for a in (action_history or [])[-15:]) or "No recent actions."
    options = ", ".join(VALID_ACTIONS)
    return (
        f"You are exploring the surroundings during qualitative NoMap object navigation.\n"
        f"Final target: {target}\n"
        f"Explore focus: {focus}\n"
        f"The target is not currently visible, so inspect the nearby {focus} surroundings.\n\n"
        f"Allowed actions: {options}\n"
        f"- move_forward moves 0.25m\n"
        f"- turn_left rotates 30 degrees left\n"
        f"- turn_right rotates 30 degrees right\n\n"
        f"Recent action history:\n{history_text}\n\n"
        f"Plan a short closed-loop exploration sequence that reveals new views around the focus.\n"
        f"Do NOT treat a single piece of furniture (shelf, cabinet, dresser, bookshelf) as the main goal; "
        f"use it only as a landmark and move toward doorways, hallways, or open space.\n"
        f"If the focus is a doorway or hallway, prioritize move_forward toward the opening after aligning.\n"
        f"Avoid repeating the same left/right turn pattern; prefer move_forward into open areas.\n"
        f"Output format:\n"
        f"REASONING: concise reasoning, max 80 words\n"
        f"ACTION_SEQUENCE: action_1, action_2, action_3\n"
        f"Rules:\n"
        f"- Use only allowed actions.\n"
        f"- Output 1 to 8 actions.\n"
        f"- Do not output stop."
    )


def build_nomap_navigation_prompt(
    target: str,
    nav_target: str,
    action_history: Optional[List[str]] = None,
) -> str:
    target = target.strip().lower()
    nav_target = nav_target.strip().lower()
    history_text = "\n".join(f"- {a}" for a in (action_history or [])[-10:]) or "No recent actions."
    options = ", ".join(VALID_ACTIONS)

    return (
        f"You are the Navigation module of a qualitative NoMap object navigation policy.\n"
        f"Final target: {target}\n"
        f"Current navigation target: {nav_target}\n"
        f"Use the current egocentric RGB image and recent actions only. Do not use maps, coordinates, or metric localization.\n\n"
        f"Allowed actions: {options}\n"
        f"- move_forward moves 0.25m\n"
        f"- turn_left rotates 30 degrees left\n"
        f"- turn_right rotates 30 degrees right\n\n"
        f"Recent action history:\n{history_text}\n\n"
        f"Plan a short qualitative action sequence to face and approach the navigation target.\n"
        f"If the direct path is blocked, turn toward a clearer nearby view instead of moving forward.\n\n"
        f"Output format:\n"
        f"TARGET_DIRECTION: left | front_left | front | front_right | right | not-visible\n"
        f"REASONING: concise spatial reasoning, max 100 words\n"
        f"ACTION_SEQUENCE: action_1, action_2, ..., action_N\n"
        f"Rules:\n"
        f"- Use only allowed actions.\n"
        f"- Output 1 to 8 actions.\n"
        f"- Do not output stop."
    )


def extract_nomap_json(answer: str) -> Optional[Dict[str, Any]]:
    if not answer:
        return None

    brace_stack = []
    start_idx = None
    for i, char in enumerate(answer):
        if char == "{":
            if start_idx is None:
                start_idx = i
            brace_stack.append(char)
        elif char == "}":
            if brace_stack:
                brace_stack.pop()
                if not brace_stack and start_idx is not None:
                    try:
                        return json.loads(answer[start_idx:i + 1])
                    except json.JSONDecodeError:
                        return None
    return None


def build_nomap_room_match_prompt() -> str:
    return (
        "Compare these two indoor navigation images and decide whether they were "
        "taken in the same physical room or hallway area. Treat different views of "
        "the same hallway, landing, or doorway area as the same place even if one "
        "view is labeled unknown. Output yes or no first, then a short reason."
    )


def normalize_nomap_room_match_answer(answer: str) -> str:
    text = (answer or "").strip()
    if not text:
        return "no"

    first_line = text.splitlines()[0].strip().lower()
    if first_line.startswith("yes"):
        return "yes"
    if first_line.startswith("no"):
        return "no"

    lower = text.lower()
    yes = bool(re.search(r"\byes\b|\bsame (physical )?(room|place|area)\b", lower))
    no = bool(re.search(r"\bno\b|\bnot the same\b|\bdifferent (room|place|area)\b", lower))
    if yes and not no:
        return "yes"
    if no and not yes:
        return "no"
    return "no"
    
def sgg_prompt(target: str) -> str:
    """The three stage idea comes from the paper SGG. 
    The concept is giving categories and relations beforehand, 
    and ask the model to do a structured analysis in three stages: category detection, instance grounding, relation extraction. 
    The prompt is designed to be strict and detailed to guide the model to output a structured scene graph in JSON format. 
    The prompt also includes an in-context example to illustrate the expected output format and level of detail."""
        
    target = target.strip().lower()

    # Define object and relation categories for structured scene graph generation
    OBJ_CLS = ["person", "chair", "table", "sofa", "bed", "tv", "lamp", "door", "window", "fridge", "oven", "sink", "toilet", "shower", "bathtub", "cabinet", "shelf", "book", "bottle", "cup", "plate", "bowl", "fork", "knife", "spoon", "plant", "picture", "mirror", "carpet", "curtain", "pillow", "blanket", "towel", "clothes", "bag", "shoe", "hat", "umbrella", "phone", "computer", "keyboard", "mouse", "remote", "clock", "vase", "candle", "toy", "game", "instrument", "sport_equipment"]
    SPATIAL_REL = ["left_of", "right_of", "above", "below", "in_front_of", "behind", "beside", "near", "far", "on", "in", "under", "over", "between", "against", "along", "through", "across", "around", "inside", "outside", "adjacent_to", "connected_to", "attached_to"]
    POSSESSIVE_REL = ["has", "belongs_to", "part_of", "contains", "owns", "made_of", "covered_by", "filled_with", "decorated_with"]
    INTERACTIVE_REL = ["sitting_on", "standing_on", "lying_on", "walking_on", "using", "holding", "wearing", "eating", "drinking", "reading", "watching", "listening", "playing", "working_on", "opening", "closing", "touching", "pointing_at", "looking_at", "facing", "leaning_on", "hanging_on", "standing_next_to", "sitting_next_to"]


    return (
        f"[Task Definition]\n"
        f"Execute a structured, three-stage visual reasoning analysis for the provided image, strictly adhering to the predefined object and relation categories. Proceed through each stage sequentially and encapsulate your outputs using the specified tags.\n"
        f"Object Categories: {OBJ_CLS}\n"
        f"Relation Predicates: Spatial Relations: {SPATIAL_REL}; Possessive Relations: {POSSESSIVE_REL}; Interactive Relations: {INTERACTIVE_REL}\n"
        f"[Chain-of-Thought]\n"
        f"Stage 1: Object Category Detection\n"
        f"Task: Identify all unique object categories in the image from the provided \"Object Categories\".\n"
        f"Requirements: Only output categories that are clearly visible and identifiable in the image. The categories must conform to the\n"
        f"predefined object categories. Maintain uniqueness (no duplicates). Output Format: Output as a JSON array within <CATEGORY> and\n"
        f"</CATEGORY> tags.\n"
        f"Stage 2: Object Instance Grounding\n"
        f"Task: Detect and localize every individual instance of the categories identified in Stage 1 sequentially.\n"
        f"Requirements: Process categories in the order identified in Stage 1. The object names must strictly correspond to the categories identified\n"
        f"in Stage 1. Assign sequential instance numbers to objects within each category (e.g., man.1, man.2, car.1). Provide precise bounding\n"
        f"boxes in [x1, y1, x2, y2] format (integer coordinates). All categories listed in Stage 1 must have instances detected in Stage 2. Output\n"
        f"Format: Output as a JSON array within <OBJECT> and </OBJECT> tags.\n"
        f"Stage 3: Multi-type Relation Extraction\n"
        f"Task: Independently analyze relations in three predicate types, examining all object pairs within each category. Three Relation\n"
        f"Categories: 1. Spatial Relations: Analyze all object pairs for spatial/topological relations. 2. Possessive Relations: Analyze all object pairs\n"
        f"for ownership, composition, and part-whole relations. 3. Interactive Relations: Analyze all object pairs for action-oriented and functional\n"
        f"relations.\n"
        f"Requirements: Sequentially analyze each object in Stage 2 as the subject against all other objects in the scene to extract meaningful\n"
        f"relations. All relations must be between objects localized in Stage 2. All relation predicates MUST belong to their respective predefined\n"
        f"category. Output Format: Output as a JSON array within <RELATION> and </RELATION> tags.\n"
        f"[In-Context Example]\n"
        f"Complete Output Example:\n"
        f"<CATEGORY>{{\"categories\": [{{\"id\": \"tree\"}}, {{\"id\": \"sidewalk\"}}, {{\"id\": \"building\"}}, {{\"id\": \"man\"}}, {{\"id\": \"bike\"}}]}}</CATEGORY>\n"
        f"<OBJECT>{{\"objects\": [{{\"id\": \"tree.1\", \"bbox\": [0, 0, 799, 557]}}, {{\"id\": \"sidewalk.1\", \"bbox\": [75, 306, 798, 596]}}, {{\"id\": \"building.1\",\n"
        f"\"bbox\": [0, 0, 222, 538]}}, {{\"id\": \"man.1\", \"bbox\": [369, 262, 446, 512]}}, {{\"id\": \"man.2\", \"bbox\": [236, 246, 296, 508]}}, {{\"id\": \"bike.1\",\n"
        f"\"bbox\": [335, 317, 362, 353]}}]}}</OBJECT>\n"
        f"<RELATION>{{\"relations\": {{\"spatial_relations\": [{{\"subject\": \"tree.1\", \"predicate\": \"beside\", \"object\": \"sidewalk.1\"}}, {{\"subject\":\n"
        f"\"building.1\", \"predicate\": \"near\", \"object\": \"tree.1\"}}], \"possession_relations\": [{{\"subject\": \"man.1\", \"predicate\": \"has\", \"object\":\n"
        f"\"bike.1\"}}], \"interaction_relations\": [{{\"subject\": \"man.1\", \"predicate\": \"standing on\", \"object\": \"sidewalk.1\"}}, {{\"subject\": \"man.2\",\n"
        f"\"predicate\": \"walking on\", \"object\": \"sidewalk.1\"}}, {{\"subject\": \"man.2\", \"predicate\": \"talking to\", \"object\": \"man.1\"}}, {{\"subject\":\n"
        f"\"bike.1\", \"predicate\": \"parked on\", \"object\": \"sidewalk.1\"}}]}}}}</RELATION>\n\n"

        f" Generate the three-stage analysis for the image:"
    )



def build_scene_graph_prompt(target=None):
    """
    生成 Scene Graph 提示给 VLM
    """
    """prompt2 = 
    You are a robot's visual reasoning assistant.
    Given the current image, output **only valid JSON** describing visible objects.
    - Include **at most 5 nodes**.
    - Each node must have a **unique object_id**.
    - Do NOT output edges or relations.
    - Do NOT repeat objects.
    - Do NOT add explanations, markdown, or commentary.
    - Output exactly one JSON object and stop immediately.

    Each object node should include:
    - object_id: unique identifier (string)
    - label: object type (string)
    - position: relative to agent ("left", "front", "right", "back", or combinations like "front_left")
    - attributes: dictionary of attributes (e.g., color, size)

    Example output:
    {
    "nodes": [
        {"object_id": "chair_1", "label": "chair", "position": "left_front", "attributes": {"color": "red"}},
        {"object_id": "table_1", "label": "table", "position": "front", "attributes": {"color": "brown"}}
    ]
    }

    Now, based on the current image, output the JSON object with **at most 5 visible objects**.
    """

    prompt = """You are a visual grounding system.

        Task: detect visible objects in the image.

        Return a JSON object:

        {
        "nodes": [
            {
            "object_id": "string",
            "label": "string",
            "position": "left/right/front/back/center",
            "attributes": {}
            }
        ]
        }

        Rules:
        - Output 1 to 5 objects.
        - Objects MUST be visually grounded in the image.
        - Do NOT output empty list unless image is completely blank.
        - If uncertain, include the most salient objects.
        - Do NOT include explanations or markdown."""
    
    return prompt

def extract_scene_graph_from_response(response_text):
    """
    将 VLM 输出解析成 local SceneGraph
    返回 GlobalSceneGraph 对象
    
    支持从包含 JSON 的文本中提取 JSON（例如在 markdown 代码块中）
    """
    if not response_text:
        print(f"[WARN] Empty response text for scene graph extraction")
        return None
    
# Try to extract JSON object: find the outermost { ... } including nested braces
    brace_stack = []
    start_idx = None
    for i, c in enumerate(response_text):
        if c == '{':
            if start_idx is None:
                start_idx = i
            brace_stack.append('{')
        elif c == '}':
            if brace_stack:
                brace_stack.pop()
                if not brace_stack:
                    end_idx = i + 1
                    json_str = response_text[start_idx:end_idx]
                    break
    else:
        print("[WARN] Could not find JSON object in response")
        print(f"[DEBUG] Response text (first 500 chars): {response_text}")
        return None

    # Try parsing the JSON
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"[WARN] Failed to parse JSON: {e}")
        print(f"[DEBUG] Extracted text: {json_str[:500]}")
        return None

    # Build local graph
    graph = GlobalSceneGraph()

    # Parse nodes
    nodes = data.get("nodes", [])
    pos_map = {"left": -1, "right": 1, "front": 1, "back": -1}
    for n in nodes:
        object_id = n.get("object_id")
        label = n.get("label")
        position = None
        if "position" in n and n["position"]:
            parts = n["position"].split("_")
            x = pos_map.get(parts[0], 0)
            y = pos_map.get(parts[1], 0) if len(parts) > 1 else 0
            position = (x, y)
        attributes = n.get("attributes", {})
        graph.nodes[object_id] = SceneGraphNode(object_id, label, position, attributes)

    # Parse edges
    edges = data.get("edges", [])
    for e in edges:
        from_node = graph.nodes.get(e.get("from"))
        to_node = graph.nodes.get(e.get("to"))
        relation = e.get("relation")
        if from_node and to_node:
            graph.edges.append(SceneGraphEdge(from_node, to_node, relation))

    return graph
