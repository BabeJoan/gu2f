"""
prompts.py

prompt templates and normalization utilies for spatial QA.

this file contains:
    - a fixed set of direction labels.
    - simple builders for visibility and direction prompts.
    - normalizers to convert free-text model outputs into discrete labels.
"""

from __future__ import annotations
from typing import Literal, Optional

from .session_types import DirectionLabel
import json
import time
import re

VALID_DIRECTIONS = [
    "left",
    "front_left",
    "front",
    "front_right",
    "right",
    "not-visible"
]



# ====== Scene Graph 数据结构 ======
class SceneGraphNode:
    def __init__(self, object_id, label, position=None, attributes=None):
        self.object_id = object_id
        self.label = label
        self.position = position  # relative to agent (x,y)
        self.attributes = attributes or {}
        self.last_seen = time.time()

class SceneGraphEdge:
    def __init__(self, from_node, to_node, relation):
        self.from_node = from_node
        self.to_node = to_node
        self.relation = relation  # e.g., "left_of", "in_front_of"

class GlobalSceneGraph:
    def __init__(self):
        self.nodes = {}  # object_id -> SceneGraphNode
        self.edges = []  # list of SceneGraphEdge

    def update_from_local(self, local_graph, action_history):
        """
        更新 global graph
        - 如果 node 已存在，则更新位置/属性
        - 否则添加新 node
        """
        for obj in local_graph.nodes.values():
            match = self.find_matching_node(obj, action_history)
            if match:
                match.position = obj.position
                match.attributes.update(obj.attributes)
                match.last_seen = time.time()
            else:
                self.nodes[obj.object_id] = obj

        # 更新 edges
        for edge in local_graph.edges:
            self.edges.append(edge)

    def find_matching_node(self, new_node, action_history):
        """
        简单匹配策略：
        - label 相同
        - 位置接近 (可扩展为 view transform + agent pose)
        """
        for node in self.nodes.values():
            if node.label == new_node.label:
                if node.position and new_node.position:
                    dx = abs(node.position[0] - new_node.position[0])
                    dy = abs(node.position[1] - new_node.position[1])
                    if dx < 1.0 and dy < 1.0:  # 可调阈值
                        return node
                else:
                    return node
        return None

    def serialize_for_prompt(self):
        """
        将 scene graph 转为自然语言 summary，用于 CoT prompt
        """
        summary = []
        for node in self.nodes.values():
            pos_str = f"({node.position[0]:.1f}, {node.position[1]:.1f})" if node.position else "unknown position"
            summary.append(f"{node.label} at {pos_str}, last_seen={int(time.time()-node.last_seen)}s ago")
        return "\n".join(summary)
    
    def to_dict(self):
        """
        将 scene graph 序列化为字典格式，用于保存到磁盘
        """
        return {
            "nodes": [
                {
                    "object_id": node.object_id,
                    "label": node.label,
                    "position": node.position,
                    "attributes": node.attributes,
                    "last_seen": node.last_seen
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "from": edge.from_node.object_id,
                    "to": edge.to_node.object_id,
                    "relation": edge.relation
                }
                for edge in self.edges
            ]
        }
    
    @classmethod
    def from_dict(cls, data):
        """
        从字典格式反序列化 scene graph
        """
        graph = cls()
        
        # Recreate nodes first
        for n_data in data.get("nodes", []):
            node = SceneGraphNode(
                n_data["object_id"],
                n_data["label"],
                n_data.get("position"),
                n_data.get("attributes", {})
            )
            node.last_seen = n_data.get("last_seen", time.time())
            graph.nodes[node.object_id] = node
        
        # Recreate edges
        for e_data in data.get("edges", []):
            from_node = graph.nodes.get(e_data["from"])
            to_node = graph.nodes.get(e_data["to"])
            if from_node and to_node:
                edge = SceneGraphEdge(from_node, to_node, e_data["relation"])
                graph.edges.append(edge)
        
        return graph
    
    def serialize_to_json(self):
        """
        序列化为 JSON 字符串，用于保存到文件
        """
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def deserialize_from_json(cls, json_str):
        """
        从 JSON 字符串反序列化
        """
        try:
            data = json.loads(json_str)
            return cls.from_dict(data)
        except Exception as e:
            print(f"[WARN] Failed to deserialize scene graph from JSON: {e}")
            return None

def build_scene_graph_prompt(target=None):
    """
    生成 Scene Graph 提示给 VLM
    """
    prompt = """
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
    return prompt

def build_visibility_prompt(target: str) -> str:
    """
    builds a strict yes/no visibility prompt for a given target object.
    """
    target = target.strip().lower()
    return (
        f"you are given an image from a first-person view. \n"
        f"Question: Is the {target} visible in the image?"
        f"Answer with a strict 'yes' or 'no'."
    )


def build_direction_prompt(target: str) -> str:
    """
    builds a strict direction question for a given target object.

    we constraint the answer space to a strict set of directions.
    """
    target = target.strip().lower()
    options = ".".join(VALID_DIRECTIONS)
    return (
        f"you are given an image where the camera is the reference point.\n"
        f"Question: If the {target} is visible, where is it relative to the camera?\n"
        f"Answer with exactly one of {options}."
    )


#def build_search_direction_prompt(target: str) -> str:
#    """
#    builds a prompt for when the target is not visible: ask the model to
#    infer the most likely direction to find the target next.
#    """
#    target = target.strip().lower()
#    options = ".".join(VALID_DIRECTIONS)
#    return (
#        f"you are given an image where the camera is the reference point.\n"
#        f"The target object {target} is not currently visible.\n"
#        f"Based on the scene context, which direction is most promising to find it next?\n"
#        f"Answer with exactly one of {options}."
#    )
    # return "right"
# def build_search_direction_prompt(target: str) -> str:
#     """
#     Prompt template for VLM to infer likely direction of a target object when it is not visible.
#     The model should reason semantically from the scene context, but **must only output one of the allowed directions**.
#     """
#     target = target.strip().lower()
#     options = ".".join(VALID_DIRECTIONS)
#     #options = ["left", "front_left", "front", "front_right", "right", "not-visible"]
# 
#     prompt = f"""
#             You are given an image from a first-person view. The target object '{target}' is NOT currently visible in the image.
#             Based on semantic reasoning about the scene (room layout, visible surroundings), infer the most likely direction relative to the camera.
# 
#             **Instructions**:
#             - Choose the MOST LIKELY direction where the object could be.
#             - Output ONLY the NUMBER of the option.
#             - Do NOT write explanations or letters.
#             - Options:
#             1. left
#             2. front_left
#             3. front
#             4. front_right
#             5. right
# 
#             Now, answer with the NUMBER of the most likely direction:
#             """
#     return prompt

#def build_search_direction_prompt_ninone(
#    target: str, 
#    global_scene_graph: Optional[str] = None,
#    action_history: Optional[list[str]] = None,
#    has_rotated_full: bool = False,
#    rotation_direction: str = "none"
#) -> str:
#    """
#    Scene graph-based Chain-of-Thought prompt for inferring target direction when not visible.
#    Uses structured reasoning: scene graph construction -> spatial reasoning -> direction inference.
#    
#    Args:
#        target: Target object name
#        global_scene_graph: Accumulated scene graph from previous observations (None for first step)
#        action_history: Recent action history (last 20 actions)
#        has_rotated_full: Whether agent has rotated 360 degrees
#        rotation_direction: Direction of full rotation ("left", "right", or "none")
#    """
#    target = target.strip().lower()
#    
#    # Build context section if we have history
#    history_context = ""
#    if global_scene_graph:
#        history_context = f"""
#**Previous Scene Graph History:**
#{global_scene_graph}
#
#**Note:** Use the above accumulated scene graph as context. Update it with new observations from the current image.
#"""
 #   
  #  # Build action history context
 #   action_context = ""
 #   if action_history:
 #       recent_actions = action_history[-20:] if len(action_history) > 20 else action_history
 #       action_summary = ", ".join(recent_actions[-10:])  # Show last 10 actions
 #       left_turns, right_turns = sum(1 for a in recent_actions if a == "turn_left"), sum(1 for a in recent_actions if a == "turn_right")
 #       net_rotation = (left_turns - right_turns) * 30  # degrees
 #       
 #       action_context = f"""
#**Recent Action History (last 10 actions):** {action_summary}
#**Rotation Analysis:**
#- Left turns: {left_turns} (each turn = 30°)
#- Right turns: {right_turns} (each turn = 30°)
#- Net rotation: {net_rotation}° ({'left' if net_rotation > 0 else 'right' if net_rotation < 0 else 'none'})
#"""
#        
#        if has_rotated_full:
#            action_context += f"""
#**⚠️ IMPORTANT: You have completed a full 360° rotation ({rotation_direction} direction).**
#This means you have explored all directions in the current location. The target '{target}' is likely:
#- In a different room or area
#- Behind a door or in a corridor
#- Need to move forward through doorways or corridors to explore new spaces#
#
#**Recommendation:** Look for doors, doorways, or corridors in the scene and suggest moving forward (front direction) to enter a new room/area.
#"""
#    
#    prompt = f"""You are a searching assistant helping a visually impaired user to find an object. You are installed in the phone and analyzing a first-person view image. The target object '{target}' is NOT currently visible.
#{history_context}
#{action_context}
#**Step 1: Build/Update Scene Graph**
#Analyze the visible scene and identify:
#- Objects: List all visible objects and furniture (e.g., sofa, table, door, window, wall, lamp, etc.)
#- Spatial relationships: Describe where each object is located relative to the camera (left, front-left, front, front-right, right)
#- Room structure: Identify room type (living room, bedroom, kitchen, etc.) and layout features (doorways, corridors, open spaces)
#- Updates: If you have previous scene graph history, update it with new observations and mark any changes#
#
#**Step 2: Spatial Reasoning**
#Based on the scene graph (including historical context) and action history, reason about where '{target}' is most likely located:
#- Consider typical locations for '{target}' in this type of room
#- Analyze which directions have unexplored space or lead to other areas
#- Consider spatial constraints (walls, furniture placement) that limit possible locations
#- Think about common object relationships (e.g., TV near sofa, door leads to other rooms)
#- Use the accumulated knowledge from previous observations to inform your reasoning
#- **If you have rotated 360°:** The target is likely in a different room. Prioritize directions that lead to doorways, corridors, or other rooms (typically "front" direction)#

#**Step 3: Direction Inference**
#Given your reasoning, determine the most promising direction to search for '{target}':
#- left: target is likely to the left side
#- front_left: target is likely ahead and slightly left
#- front: target is likely directly ahead
#- front_right: target is likely ahead and slightly right
#- right: target is likely to the right side
#
#**Output Format:**
#Provide your reasoning in the format:
#```
#Scene Graph:
#[Your complete scene graph analysis, including updates from previous observations]
#
#Reasoning:
#[Your spatial reasoning using the accumulated scene graph]
#
#Direction:
#[Your final direction choice]
#```
#
#Then, output ONLY the direction label (one of: left, front_left, front, front_right, right) on a new line.
#"""
#    return prompt

def build_search_direction_prompt(target, action_history=None, has_rotated_full=False, rotation_direction=None):
    """
    构建搜索方向提示，使用 global scene graph 和历史动作
    """
    # --- 序列化 global scene graph ---
#    if global_scene_graph:
#        sg_summary = global_scene_graph.serialize_for_prompt()
#    else:
#        sg_summary = "No objects have been observed yet."

    # --- 序列化 action history ---
    if action_history:
        actions_str = ", ".join(action_history[-15:])  # 只取最近 15 步
    else:
        actions_str = "No previous actions."
    
    options = ".".join(VALID_DIRECTIONS)

    # --- 构建提示 ---
    prompt = f"""
You are a navigation reasoning assistant for a visually impaired user.

The target object is: {target}.


Previous actions taken by the agent:
{actions_str}

"""

    if has_rotated_full:
        prompt += f"Note: The agent has already completed a full 360° rotation in {rotation_direction} direction and has not found the target.\n"

    prompt += """
Based on the rgb image and above information, infer the most promising direction to move in order to find the target object.


**Step 1: Spatial Reasoning**
Based on the image and action history, reason about where '{target}' is most likely located:
- Consider typical locations for '{target}' in this type of room
- Analyze which directions have unexplored space or lead to other areas
- Consider spatial constraints (walls, furniture placement) that limit possible locations
- Think about common object relationships (e.g., TV near sofa, door leads to other rooms)
- Use the accumulated knowledge from previous observations to inform your reasoning
- **If you have rotated 360° and have not found the target:** The target is likely in a different room. Prioritize moving forward and turn to directions that lead to doorways, corridors, or other rooms


**Step 2: Direction Inference**
Given your reasoning, determine the most promising direction to search for '{target}':
- left: target is likely to the left side
- front_left: target is likely ahead and slightly left or the agent needs for further exploration
- front: target is likely directly ahead or the agent needs for further exploration
- front_right: target is likely ahead and slightly right the agent needs for further exploration
- right: target is likely to the right side

**Output Format:**
Provide your reasoning in the format:
```
Reasoning:
[Your spatial reasoning, ≤ 150 tokens]

Direction:
[Your final direction choice]
```
"""
#Then, output ONLY the direction label (one of: left, front_left, front, front_right, right) on a new line.
    return prompt
  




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

def normalize_direction(answer: str) -> DirectionLabel:
    """
    Map a free-text answer to one of VALID_DIRECTIONS.

    Strategy:
    - lowercase and strip
    - prefer exact known labels
    - fall back to keyword-based matching
    - default to 'not-visible' if nothing matches
    """
    if answer is None:
        return "not-visible"

    a = answer.strip().lower()

    if a in VALID_DIRECTIONS:
        return a 
    
    a = a.replace("  ", " ")
    if "front" in a and "left"  in a:
        return "front_left"
    if "front" in a and "right" in a:
        return "front_right"
    if "front" in a or "center" in a or "straight"  in a:
        return "front"
    if "left" in a:
        return "left"
    if "right" in a:
        return "right"
    
    if "behind" in a or "back" in a or "rear" in a:
        return "not-visible"
    if "not visible" in a or "invisible" in a or "cannot see" in a:
        return "not-visible"

    return "not-visible"

# Trial 3: output sequnce actions
VALID_ACTIONS = [
    "move_forward",
    "turn_left",
    "turn_right",
    "stop"
]

def build_action_sequence_prompt(target, action_history=None, has_rotated_full=False, rotation_direction=None):

    if action_history:
        actions_str = ", ".join(action_history[-20:])
    else:
        actions_str = "No previous actions."

    prompt = f"""
You are a navigation planning assistant for a visually impaired user.

The target object is: {target}

Previous actions taken by the agent:
{actions_str}
"""

    if has_rotated_full:
        prompt += f"\nNote: The agent has already completed a full 360° rotation in {rotation_direction} direction.\n"

    prompt += f"""
Based on the current RGB image and the navigation history, plan a short sequence of actions to help the agent find and go through the door or hallway to get into another room, and find the target object "{target}".

The goal is to explore efficiently and move towards likely locations of the target.

You should:
- Use visual clues (doors, corridors, open spaces)
- Consider typical object placement
- Avoid repeating useless rotations
- If the target is not visible, prioritize exploration toward new areas

Available actions:
- move_forward
- turn_left
- turn_right


Rules:
- Output 5 actions
- Actions must be from the allowed list
- Do NOT repeat the same action more than 5 times in a row
- If the target is clearly visible and reachable, move towards it

Output format:

'''
Reasoning:
<your reasoning>

ActionSequence:
action1, action2, action3, action4, action5
'''

Only output 5 actions and exactly in this format.
"""
    return prompt


def normalize_action_sequence(answer: str, max_len=8):
    """
    Extract action sequence from VLM output.

    Expected format:

    Reasoning:
    ...

    ActionSequence:
    action1, action2, action3
    """

    if answer is None:
        return ["stop"]

    text = answer.strip().lower()

    # 尝试定位 ActionSequence 段
    if "actionsequence" in text:
        seq_part = text.split("actionsequence", 1)[-1]
    else:
        # fallback: 从全文找动作
        seq_part = text

    # 清理符号
    seq_part = seq_part.replace(":", " ").replace("\n", " ").strip()

    tokens = [t.strip() for t in seq_part.split(",")]

    actions = []
    for t in tokens:
        t = t.replace(".", "").strip()
        if t in VALID_ACTIONS:
            actions.append(t)

    # fallback：关键词匹配
    if not actions:
        if "forward" in text:
            actions.append("move_forward")
        if "left" in text:
            actions.append("turn_left")
        if "right" in text:
            actions.append("turn_right")

    if not actions:
        actions = ["stop"]

    return actions[:max_len]


def sanitize_action_sequence(actions):
    cleaned = []
    last = None
    repeat = 0

    for a in actions:
        if a == last:
            repeat += 1
            if repeat >= 3:
                continue
        else:
            repeat = 0

        cleaned.append(a)
        last = a

    if not cleaned:
        return ["stop"]

    return cleaned
