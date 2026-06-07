import time
import json
import os
from typing import Any, Callable, Dict, Optional
from src.session_paths import get_session_dirs
import numpy as np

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

SCENE_GRAPHS = {}
NOMAP_SPACE_MEMORY: Dict[str, Dict[str, Any]] = {}

def get_scene_graph_path(session_id: str) -> str:
    """Get the file path where scene graph is saved for a session."""
    session_dir, _, _ = get_session_dirs(session_id)
    return os.path.join(session_dir, "scene_graph.json")


def get_scene_graph(session_id: str) -> Optional[GlobalSceneGraph]:
    """Get the accumulated scene graph for a session. Loads from disk if not in memory."""
    # Check memory first
    if session_id in SCENE_GRAPHS:
        return SCENE_GRAPHS[session_id]
    
    # Try loading from disk
    scene_graph_path = get_scene_graph_path(session_id)
    if os.path.exists(scene_graph_path):
        try:
            with open(scene_graph_path, 'r', encoding='utf-8') as f:
                json_str = f.read()
                scene_graph = GlobalSceneGraph.deserialize_from_json(json_str)
                if scene_graph:
                    SCENE_GRAPHS[session_id] = scene_graph  # Cache in memory
                    return scene_graph
        except Exception as e:
            print(f"[WARN] Failed to load scene graph from {scene_graph_path}: {e}")
    
    # Return empty graph if nothing found
    return None


def update_scene_graph(session_id: str, local_scene_graph: Optional[GlobalSceneGraph], action_history: Optional[list[str]] = None) -> None:
    """Update the global scene graph for a session with new observations and save to disk."""
    if local_scene_graph:
        # Get or create global scene graph
        if session_id not in SCENE_GRAPHS or SCENE_GRAPHS[session_id] is None:
            SCENE_GRAPHS[session_id] = GlobalSceneGraph()
        
        # Merge local graph into global graph using update_from_local
        global_graph = SCENE_GRAPHS[session_id]
        global_graph.update_from_local(local_scene_graph, action_history or [])
        
        # Save to disk
        scene_graph_path = get_scene_graph_path(session_id)
        try:
            with open(scene_graph_path, 'w', encoding='utf-8') as f:
                f.write(global_graph.serialize_to_json())
        except Exception as e:
            print(f"[WARN] Failed to save scene graph to {scene_graph_path}: {e}")


DOOR_OBJECT_LABELS = {
    "door",
    "doorway",
    "opening",
    "archway",
    "entrance",
    "exit",
}


def get_nomap_space_memory(session_id: str) -> Dict[str, Any]:
    if session_id not in NOMAP_SPACE_MEMORY:
        NOMAP_SPACE_MEMORY[session_id] = {
            "rooms": {},
            "transitions": [],
            "current_room": None,
            "visited_rooms": [],
            "rooms_explored": {},
        }
    memory = NOMAP_SPACE_MEMORY[session_id]
    memory.setdefault("visited_rooms", [])
    memory.setdefault("rooms_explored", {})
    return memory


def get_nomap_space_memory_path(session_id: str) -> str:
    session_dir, _, _ = get_session_dirs(session_id)
    return os.path.join(session_dir, "nomap_space_memory.json")


def save_nomap_space_memory(session_id: str, memory: Dict[str, Any]) -> None:
    memory_path = get_nomap_space_memory_path(session_id)
    try:
        with open(memory_path, "w", encoding="utf-8") as f:
            json.dump(memory, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[WARN][NoMap] Failed to save space memory to {memory_path}: {e}")


GENERIC_ROOM_OBJECTS = {
    "ceiling",
    "floor",
    "wall",
    "light",
    "light_switch",
}

def normalize_nomap_object_label(label: Any) -> str:
    return str(label).strip().lower().replace("_", " ")


def infer_nomap_room_type(room_type: str, objects: list[str], descriptions: list[str]) -> str:
    room_type = str(room_type or "unknown").strip().lower() or "unknown"
    text = " ".join(descriptions).lower()
    object_set = {normalize_nomap_object_label(obj) for obj in objects}

    if room_type != "unknown":
        return room_type
    if "hallway" in text or "corridor" in text or "landing" in text or "stairs" in object_set:
        return "hallway"
    if "bathroom" in text or {"sink", "toilet", "shower", "bathtub"} & object_set:
        return "bathroom"
    if "kitchen" in text or {"counter", "oven", "fridge", "stove"} & object_set:
        return "kitchen"
    if "bedroom" in text or "bed" in object_set:
        return "bedroom"
    return room_type


def nomap_room_types_compatible(type_a: str, type_b: str) -> bool:
    if type_a == type_b:
        return True
    return "unknown" in {type_a, type_b}


def get_nomap_room_frame_path(session_id: str, frame_idx: int) -> Optional[str]:
    _, images_dir, _ = get_session_dirs(session_id)
    frame_path = os.path.join(images_dir, f"frame_{frame_idx:04d}.png")
    return frame_path if os.path.exists(frame_path) else None


def get_nomap_room_match_image(session_id: str, room: Dict[str, Any]) -> Optional[str]:
    frame_scores: Dict[int, int] = {}
    for frames in room.get("objects", {}).values():
        for frame_idx in frames:
            try:
                frame_scores[int(frame_idx)] = frame_scores.get(int(frame_idx), 0) + 1
            except (TypeError, ValueError):
                continue

    if frame_scores:
        candidate_frames = sorted(frame_scores, key=lambda idx: (frame_scores[idx], idx), reverse=True)
    else:
        candidate_frames = [int(frame_idx) for frame_idx in reversed(room.get("representative_frames", []))]

    for frame_idx in candidate_frames:
        frame_path = get_nomap_room_frame_path(session_id, int(frame_idx))
        if frame_path:
            return frame_path
    return None


def score_nomap_room_match(room: Dict[str, Any], room_type: str, visible_objects: list[str], description: str) -> float:
    candidate_objects = {normalize_nomap_object_label(obj) for obj in room.get("objects", {}).keys()}
    current_objects = {normalize_nomap_object_label(obj) for obj in visible_objects}
    informative_candidate = candidate_objects - GENERIC_ROOM_OBJECTS
    informative_current = current_objects - GENERIC_ROOM_OBJECTS

    object_score = 0.0
    union = informative_candidate | informative_current
    if union:
        object_score = len(informative_candidate & informative_current) / len(union)

    descriptions = room.get("descriptions", [])
    candidate_type = infer_nomap_room_type(room.get("room_type", "unknown"), list(candidate_objects), descriptions)
    current_type = infer_nomap_room_type(room_type, visible_objects, [description])
    if not nomap_room_types_compatible(candidate_type, current_type):
        return -1.0

    type_score = 0.35 if candidate_type == current_type and candidate_type != "unknown" else 0.15
    text = " ".join(descriptions).lower()
    desc_score = 0.25 if description and description.lower() in text else 0.0
    hallway_score = 0.25 if candidate_type == current_type == "hallway" else 0.0
    return type_score + object_score + desc_score + hallway_score


def _ensure_room_schema(room: Dict[str, Any]) -> Dict[str, Any]:
    room.setdefault("objects", {})
    room.setdefault("representative_frames", [])
    room.setdefault("descriptions", [])
    room.setdefault("exits", [])
    room.setdefault("frontiers", [])
    room.setdefault("search_passes", 0)
    return room


def _parse_boolish(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"false", "no", "0", "non-traversable", "blocked"}:
        return False
    if text in {"true", "yes", "1", "traversable"}:
        return True
    return default


def doors_visible_in_sub_memory(sub_memory: Dict[str, Any], traversable_only: bool = False) -> list[Dict[str, str]]:
    doors: list[Dict[str, str]] = []
    raw_doors = sub_memory.get("doors")
    if isinstance(raw_doors, list):
        for item in raw_doors:
            if not isinstance(item, dict):
                continue
            if traversable_only and not _parse_boolish(item.get("traversable"), default=True):
                continue
            bearing = str(item.get("bearing") or item.get("direction") or "front").strip().lower()
            desc = str(item.get("description") or "doorway").strip().lower()
            doors.append(
                {
                    "bearing": bearing,
                    "description": desc,
                    "traversable": _parse_boolish(item.get("traversable"), default=True),
                    "door_centered": str(item.get("door_centered") or "unknown").strip().lower(),
                }
            )
    visible = sub_memory.get("visible_objects") or []
    if isinstance(visible, list):
        for obj in visible:
            label = normalize_nomap_object_label(obj)
            if label in DOOR_OBJECT_LABELS or "door" in label or "doorway" in label:
                doors.append(
                    {
                        "bearing": "front",
                        "description": label,
                        "traversable": True,
                        "door_centered": "unknown",
                    }
                )
    return doors


def pick_traversable_door_in_view(sub_memory: Dict[str, Any]) -> list[Dict[str, str]]:
    return doors_visible_in_sub_memory(sub_memory, traversable_only=True)


def qualitative_location_from_bearing(bearing: Any) -> int:
    text = str(bearing or "front").strip().lower()
    if "left" in text:
        return -1
    if "right" in text:
        return 1
    return 0


def bearing_from_qualitative_location(location: Any, fallback: str = "front") -> str:
    try:
        loc = int(location)
    except (TypeError, ValueError):
        return fallback
    if loc < 0:
        return "left"
    if loc > 0:
        return "right"
    return "front"


def normalize_semantic_frontiers(sub_memory: Dict[str, Any]) -> list[Dict[str, Any]]:
    frontiers: list[Dict[str, Any]] = []
    raw_frontiers = sub_memory.get("frontiers")
    if isinstance(raw_frontiers, list):
        for item in raw_frontiers:
            if not isinstance(item, dict):
                continue
            try:
                qloc = int(item.get("qualitative_location"))
            except (TypeError, ValueError):
                qloc = 0
            qloc = -1 if qloc < 0 else 1 if qloc > 0 else 0
            ftype = str(item.get("type") or "opening").strip().lower()
            desc = str(item.get("description") or item.get("type") or "semantic frontier").strip().lower()
            if any(
                word in f"{ftype} {desc}"
                for word in ("window", "outside view", "closet", "wardrobe", "storage", "alcove", "niche")
            ):
                continue
            frontiers.append(
                {
                    "type": ftype,
                    "qualitative_location": qloc,
                    "description": desc,
                    "leads_to_room_type": str(item.get("leads_to_room_type") or "unknown").strip().lower(),
                    "visible_beyond_objects": [
                        normalize_nomap_object_label(obj)
                        for obj in item.get("visible_beyond_objects", [])
                        if normalize_nomap_object_label(obj)
                    ]
                    if isinstance(item.get("visible_beyond_objects"), list)
                    else [],
                }
            )
    return frontiers


def _frontier_id(frontier: Dict[str, Any]) -> str:
    ftype = str(frontier.get("type") or "opening").strip().lower().replace(" ", "_")
    desc = str(frontier.get("description") or ftype).strip().lower().replace(" ", "_")
    return f"{ftype}_{desc}"[:96]


def register_semantic_frontiers(
    room: Dict[str, Any],
    frontiers: list[Dict[str, Any]],
    frame_idx: int,
) -> None:
    _ensure_room_schema(room)
    stored = room["frontiers"]
    for frontier in frontiers:
        fid = _frontier_id(frontier)
        existing = next((item for item in stored if item.get("frontier_id") == fid), None)
        qloc = int(frontier.get("qualitative_location", 0))
        observation = [int(frame_idx), qloc]
        if existing is None:
            existing = {
                "frontier_id": fid,
                "type": frontier.get("type", "opening"),
                "description": frontier.get("description", "semantic frontier"),
                "observations": [observation],
                "explored": False,
                "semantic_beyond": {
                    "room_type": frontier.get("leads_to_room_type", "unknown"),
                    "objects": frontier.get("visible_beyond_objects", []),
                },
            }
            stored.append(existing)
        else:
            existing.setdefault("observations", []).append(observation)
            existing["observations"] = existing["observations"][-12:]
            beyond = existing.setdefault("semantic_beyond", {"room_type": "unknown", "objects": [], "descriptions": []})
            room_type = str(frontier.get("leads_to_room_type") or "unknown").strip().lower()
            if beyond.get("room_type") in {None, "", "unknown"} and room_type != "unknown":
                beyond["room_type"] = room_type
            objects = set(beyond.get("objects") or [])
            objects.update(frontier.get("visible_beyond_objects") or [])
            beyond["objects"] = sorted(objects)


def frontier_target_relevance(target: str, frontier: Dict[str, Any]) -> float:
    target = normalize_nomap_object_label(target)
    beyond = frontier.get("semantic_beyond") or {}
    room_type = normalize_nomap_object_label(beyond.get("room_type", "unknown"))
    objects = {normalize_nomap_object_label(obj) for obj in beyond.get("objects", [])}
    score = 0.0
    if target and any(target == obj or target in obj or obj in target for obj in objects):
        score += 3.0
    target_room_hints = {
        "bed": {"bedroom"},
        "pillow": {"bedroom"},
        "toilet": {"bathroom"},
        "sink": {"bathroom", "kitchen"},
        "oven": {"kitchen"},
        "fridge": {"kitchen"},
        "chair": {"dining_room", "office", "living_room"},
        "sofa": {"living_room"},
        "tv": {"living_room"},
        "desk": {"office", "bedroom"},
    }
    for key, rooms in target_room_hints.items():
        if key in target and room_type in rooms:
            score += 1.2
    return score


def iter_unexplored_frontiers(memory: Dict[str, Any]) -> list[Dict[str, Any]]:
    candidates: list[Dict[str, Any]] = []
    current_room = memory.get("current_room")
    for room_id, room in memory.get("rooms", {}).items():
        for frontier in _ensure_room_schema(room).get("frontiers", []):
            if frontier.get("explored"):
                continue
            candidate = dict(frontier)
            candidate["room_id"] = room_id
            candidate["is_current_room"] = room_id == current_room
            candidates.append(candidate)
    return candidates


def select_semantic_frontier(memory: Dict[str, Any], target: str, sub_memory: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    current_frontiers = normalize_semantic_frontiers(sub_memory)
    if current_frontiers:
        # Current-view frontiers are cheapest and avoid long blind revisits.
        def current_score(frontier: Dict[str, Any]) -> tuple[float, int]:
            qloc = int(frontier.get("qualitative_location", 0))
            center_bonus = 2 if qloc == 0 else 0
            target_bonus = frontier_target_relevance(
                target,
                {"semantic_beyond": {"room_type": frontier.get("leads_to_room_type", "unknown"), "objects": frontier.get("visible_beyond_objects", [])}},
            )
            return (center_bonus + target_bonus, -abs(qloc))

        best = sorted(current_frontiers, key=current_score, reverse=True)[0]
        return {
            "source": "current_view",
            "room_id": memory.get("current_room"),
            **best,
        }

    candidates = iter_unexplored_frontiers(memory)
    if not candidates:
        return None

    def memory_score(frontier: Dict[str, Any]) -> tuple[float, int, int]:
        relevance = frontier_target_relevance(target, frontier)
        current_bonus = 1.0 if frontier.get("is_current_room") else 0.0
        observations = frontier.get("observations") or []
        center_observations = [obs for obs in observations if len(obs) >= 2 and int(obs[1]) == 0]
        selected_observation = (center_observations or observations or [[0, 0]])[-1]
        selected_frame = selected_observation[0]
        try:
            frame_score = int(selected_frame)
        except (TypeError, ValueError):
            frame_score = 0
        return (relevance + current_bonus, 1 if center_observations else 0, frame_score)

    selected = sorted(candidates, key=memory_score, reverse=True)[0]
    selected = dict(selected)
    selected["source"] = "memory"
    observations = selected.get("observations") or []
    center_observations = [obs for obs in observations if len(obs) >= 2 and int(obs[1]) == 0]
    selected_observation = (center_observations or observations or [[None, 0]])[-1]
    selected["selected_frame"] = selected_observation[0]
    selected["qualitative_location"] = selected_observation[1]
    return selected


def register_room_doors(
    room: Dict[str, Any],
    doors: list[Dict[str, str]],
    frame_idx: int,
) -> None:
    _ensure_room_schema(room)
    exits = room["exits"]
    for door in doors:
        if not _parse_boolish(door.get("traversable"), default=True):
            continue
        bearing = str(door.get("bearing") or "front").strip().lower()
        desc = str(door.get("description") or "doorway").strip().lower()
        door_id = f"{bearing}_{desc}"
        existing = next((e for e in exits if e.get("door_id") == door_id), None)
        if existing is None:
            exits.append(
                {
                    "door_id": door_id,
                    "bearing": bearing,
                    "description": desc,
                    "traversable": True,
                    "first_seen_frame": frame_idx,
                    "last_seen_frame": frame_idx,
                    "explored": False,
                }
            )
        else:
            existing["last_seen_frame"] = frame_idx
            existing["traversable"] = True


def mark_room_visited(memory: Dict[str, Any], room_id: Optional[str]) -> None:
    if not room_id:
        return
    visited = memory.setdefault("visited_rooms", [])
    if room_id not in visited:
        visited.append(room_id)


def room_has_unexplored_exits(memory: Dict[str, Any], room_id: Optional[str]) -> bool:
    if not room_id:
        return False
    room = memory.get("rooms", {}).get(room_id)
    if not room:
        return False
    return pick_unexplored_door(memory, room_id) is not None


def mark_room_explored(memory: Dict[str, Any], room_id: Optional[str], explored: bool = True) -> None:
    if not room_id:
        return
    # Do not mark fully searched while doors from this room are still unexplored.
    if explored and room_has_unexplored_exits(memory, room_id):
        explored = False
    memory.setdefault("rooms_explored", {})[room_id] = bool(explored)
    room = memory.get("rooms", {}).get(room_id)
    if room is not None:
        room["search_passes"] = int(room.get("search_passes", 0)) + (1 if explored else 0)


def object_overlap_with_room(room: Dict[str, Any], visible_objects: list[str]) -> float:
    candidate_objects = {normalize_nomap_object_label(obj) for obj in room.get("objects", {}).keys()}
    current_objects = {normalize_nomap_object_label(obj) for obj in visible_objects}
    informative_candidate = candidate_objects - GENERIC_ROOM_OBJECTS
    informative_current = current_objects - GENERIC_ROOM_OBJECTS
    union = informative_candidate | informative_current
    if not union:
        return 0.0
    return len(informative_candidate & informative_current) / len(union)


def is_limited_furniture_view(
    room_type: str,
    visible_objects: list[str],
    description: str,
    sub_memory: Optional[Dict[str, Any]] = None,
) -> bool:
    return False


def anchor_room_for_limited_view(
    memory: Dict[str, Any],
    current_room: Optional[str],
    room_type: str,
    visible_objects: list[str],
    description: str,
    sub_memory: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    Keep current_room when a tight view (e.g. bookshelf close-up) would wrongly spawn unknown_* rooms.
    """
    if not current_room or current_room not in memory.get("rooms", {}):
        return None
    room = memory["rooms"][current_room]
    overlap = object_overlap_with_room(room, visible_objects)
    if room_type != "unknown" and room.get("room_type") == room_type:
        return current_room
    if overlap >= 0.12:
        return current_room
    return None


def find_room_with_unexplored_door(memory: Dict[str, Any]) -> Optional[tuple[str, Dict[str, Any]]]:
    for room_id, room in memory.get("rooms", {}).items():
        door = pick_unexplored_door(memory, room_id)
        if door:
            return room_id, door
    return None


def pick_unexplored_door(memory: Dict[str, Any], room_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not room_id:
        return None
    room = memory.get("rooms", {}).get(room_id)
    if not room:
        return None
    for exit_info in _ensure_room_schema(room).get("exits", []):
        if not exit_info.get("explored"):
            return exit_info
    return None


def mark_door_explored(memory: Dict[str, Any], room_id: Optional[str], door_id: Optional[str]) -> None:
    if not room_id or not door_id:
        return
    room = memory.get("rooms", {}).get(room_id)
    if not room:
        return
    for exit_info in room.get("exits", []):
        if exit_info.get("door_id") == door_id:
            exit_info["explored"] = True
            break


def mark_door_unexplored(memory: Dict[str, Any], room_id: Optional[str], door_id: Optional[str]) -> None:
    if not room_id or not door_id:
        return
    room = memory.get("rooms", {}).get(room_id)
    if not room:
        return
    for exit_info in room.get("exits", []):
        if exit_info.get("door_id") == door_id:
            exit_info["explored"] = False
            break


def pick_unexplored_traversable_door(memory: Dict[str, Any], room_id: Optional[str]) -> Optional[Dict[str, Any]]:
    door = pick_unexplored_door(memory, room_id)
    if door is None:
        return None
    if door.get("traversable") is False:
        return None
    return door


def verify_cross_door_success(
    memory: Dict[str, Any],
    cross_door_state: Dict[str, Any],
    sub_memory: Dict[str, Any],
    model: Any,
    rgb: np.ndarray,
    infer_lock: Any,
) -> tuple[bool, str]:
    from src.prompts import build_nomap_cross_door_success_prompt, normalize_yes_no

    from_room = cross_door_state.get("from_room")
    from_room_type = str(cross_door_state.get("from_room_type") or "unknown").lower()
    room_type = str(sub_memory.get("room_type") or "unknown").strip().lower()
    view_scope = str(sub_memory.get("view_scope") or "").strip().lower()
    visible = sub_memory.get("visible_objects") or []
    description = str(sub_memory.get("description") or "")

    if is_limited_furniture_view(room_type, visible, description, sub_memory=sub_memory):
        return False, "limited_furniture_view"

    if view_scope == "room":
        overlap_drop = False
        if from_room and from_room in memory.get("rooms", {}):
            overlap = object_overlap_with_room(memory["rooms"][from_room], visible)
            baseline = float(cross_door_state.get("baseline_overlap", 0.0))
            overlap_drop = overlap <= max(0.05, baseline - 0.15)
        if room_type != "unknown" and room_type != from_room_type:
            return True, f"room_type_changed:{from_room_type}->{room_type}"
        if overlap_drop:
            return True, "overlap_drop_with_room_scope"

    if room_type not in {"unknown", from_room_type} and from_room_type != "unknown":
        return True, f"room_type_changed:{from_room_type}->{room_type}"

    desc = cross_door_state.get("description", "doorway")
    prompt = build_nomap_cross_door_success_prompt(from_room_type, desc)
    with infer_lock:
        out = model.infer(rgb, prompt)
    answer = out.get("answer", "")
    if normalize_yes_no(answer) == "yes":
        return True, f"vlm_yes:{answer[:80]}"

    return False, f"vlm_no:{answer[:80]}"


def force_new_room_after_crossing(
    memory: Dict[str, Any],
    from_room_id: Optional[str],
    room_type: str,
    frame_idx: int,
) -> str:
    """After a cross-door macro, create a distinct room id instead of merging by type."""
    room_type = str(room_type or "unknown").strip().lower() or "unknown"
    same_type_count = sum(1 for room in memory.get("rooms", {}).values() if room.get("room_type") == room_type)
    room_id = f"{room_type}_{same_type_count + 1}"
    memory.setdefault("rooms", {})[room_id] = {
        "room_type": room_type,
        "objects": {},
        "representative_frames": [frame_idx],
        "descriptions": [],
        "exits": [],
        "search_passes": 0,
    }
    if from_room_id and from_room_id != room_id:
        memory.setdefault("transitions", []).append(
            {
                "from": from_room_id,
                "to": room_id,
                "frame": frame_idx,
                "via": "door",
            }
        )
    memory["current_room"] = room_id
    mark_room_visited(memory, room_id)
    return room_id


def suggest_boid_desire(memory: Dict[str, Any], sub_memory: Dict[str, Any]) -> Dict[str, str]:
    """
    Deterministic fallback when the search VLM output is weak.
    """
    current_room_id = memory.get("current_room")
    doors_now = pick_traversable_door_in_view(sub_memory)
    unexplored = pick_unexplored_traversable_door(memory, current_room_id)

    global_door = find_room_with_unexplored_door(memory)
    if global_door and is_limited_furniture_view(
        str(sub_memory.get("room_type") or "unknown"),
        sub_memory.get("visible_objects") or [],
        str(sub_memory.get("description") or ""),
        sub_memory=sub_memory,
    ):
        door_room_id, door = global_door
        if door_room_id != current_room_id:
            return {
                "desire": "revisit_memory",
                "subgoal": f"return toward {door_room_id} exit",
                "focus": door.get("description", "doorway"),
                "revisit_target_type": "room",
                "revisit_target": door_room_id,
            }

    if doors_now and unexplored:
        bearing = doors_now[0].get("bearing", "front")
        return {
            "desire": "cross_door",
            "subgoal": f"walk through doorway at {bearing}",
            "focus": f"doorway at {bearing}",
        }

    rooms = memory.get("rooms", {})
    visited = set(memory.get("visited_rooms", []))
    unvisited = [rid for rid in rooms if rid not in visited and rid != current_room_id]
    if unvisited:
        rid = unvisited[0]
        room = rooms[rid]
        return {
            "desire": "revisit_memory",
            "subgoal": f"return to {rid}",
            "focus": room.get("room_type", "room"),
            "revisit_target_type": "room",
            "revisit_target": rid,
        }

    if unexplored:
        return {
            "desire": "cross_door",
            "subgoal": f"reach remembered doorway {unexplored.get('door_id')}",
            "focus": unexplored.get("description", "doorway"),
        }

    explored_flag = memory.get("rooms_explored", {}).get(current_room_id, False)
    if current_room_id and not explored_flag:
        return {
            "desire": "explore_room",
            "subgoal": "scan current room for doors and target clues",
            "focus": "current room",
        }

    return {
        "desire": "find_doorway",
        "subgoal": "locate a doorway or hallway leading to another room",
        "focus": "doorway or hallway",
    }


def find_nomap_matching_room(
    session_id: str,
    memory: Dict[str, Any],
    room_type: str,
    visible_objects: list[str],
    description: str,
    current_image: Any = None,
    room_matcher: Optional[Callable[[str, Any], bool]] = None,
) -> Optional[str]:
    scored_rooms = []
    current_room = memory.get("current_room")
    for room_id, room in memory.get("rooms", {}).items():
        score = score_nomap_room_match(room, room_type, visible_objects, description)
        if score < 0:
            continue
        if room_id == current_room:
            score += 0.15
        scored_rooms.append((score, room_id, room))

    scored_rooms.sort(reverse=True, key=lambda item: item[0])

    visual_candidates = [(score, room_id, room) for score, room_id, room in scored_rooms if score >= 0.35]
    for score, room_id, room in visual_candidates[:4]:
        candidate_image = get_nomap_room_match_image(session_id, room)
        if room_matcher and current_image is not None and candidate_image:
            try:
                if room_matcher(candidate_image, current_image):
                    print(f"[DEBUG][NoMap][RoomMatch] visual match: {room_id} score={score:.2f}")
                    return room_id
            except Exception as e:
                print(f"[WARN][NoMap][RoomMatch] failed for {room_id}: {e}")

    if scored_rooms and scored_rooms[0][0] >= 0.65:
        score, room_id, _ = scored_rooms[0]
        print(f"[DEBUG][NoMap][RoomMatch] semantic match: {room_id} score={score:.2f}")
        return room_id

    return None


def merge_nomap_space_memory(
    session_id: str,
    sub_memory: Dict[str, Any],
    frame_idx: int,
    current_image: Any = None,
    room_matcher: Optional[Callable[[str, Any], bool]] = None,
    force_new_room: bool = False,
    previous_action: str = "",
    resolved_room_id: Optional[str] = None,
) -> Dict[str, Any]:
    memory = get_nomap_space_memory(session_id)
    room_type = str(sub_memory.get("room_type") or "unknown").strip().lower() or "unknown"
    visible_objects = sub_memory.get("visible_objects") or []
    if not isinstance(visible_objects, list):
        visible_objects = []
    visible_objects = [normalize_nomap_object_label(obj) for obj in visible_objects if normalize_nomap_object_label(obj)]
    description = str(sub_memory.get("description") or "").strip()
    frontiers_in_view = normalize_semantic_frontiers(sub_memory)

    current_room = memory.get("current_room")
    current_room_type = None
    if current_room and current_room in memory["rooms"]:
        current_room_type = memory["rooms"][current_room]["room_type"]

    anchored = anchor_room_for_limited_view(
        memory, current_room, room_type, visible_objects, description, sub_memory=sub_memory
    )

    if resolved_room_id and resolved_room_id in memory["rooms"]:
        room_id = resolved_room_id
        if current_room and current_room != room_id:
            memory.setdefault("transitions", []).append(
                {
                    "from": current_room,
                    "to": room_id,
                    "frame": frame_idx,
                    "via": "room_identity",
                }
            )
        memory["current_room"] = room_id
    elif force_new_room:
        if room_type == "unknown" or is_limited_furniture_view(
            room_type, visible_objects, description, sub_memory=sub_memory
        ):
            force_new_room = False
            room_id = anchored or current_room
        else:
            room_id = force_new_room_after_crossing(memory, current_room, room_type, frame_idx)
    elif anchored:
        room_id = anchored
    elif current_room and current_room_type == room_type:
        room_id = current_room
    elif current_room and previous_action and "move forward" not in previous_action.lower():
        room_id = current_room
    else:
        room_id = find_nomap_matching_room(
            session_id,
            memory,
            room_type,
            visible_objects,
            description,
            current_image=current_image,
            room_matcher=room_matcher,
        )
        if not room_id:
            if (
                room_type == "unknown"
                and current_room
                and current_room in memory["rooms"]
                and is_limited_furniture_view(
                    room_type, visible_objects, description, sub_memory=sub_memory
                )
            ):
                room_id = current_room
            else:
                same_type_count = sum(1 for room in memory["rooms"].values() if room["room_type"] == room_type)
                room_id = f"{room_type}_{same_type_count + 1}"
                memory["rooms"][room_id] = _ensure_room_schema(
                    {
                        "room_type": room_type,
                        "objects": {},
                        "representative_frames": [],
                        "descriptions": [],
                    }
                )
        if current_room and current_room != room_id:
            memory.setdefault("transitions", []).append(
                {
                    "from": current_room,
                    "to": room_id,
                    "frame": frame_idx,
                    "via": "observation",
                }
            )
        memory["current_room"] = room_id

    room = _ensure_room_schema(memory["rooms"][room_id])
    if room.get("room_type") == "unknown" and room_type != "unknown":
        room["room_type"] = room_type
    room["representative_frames"].append(frame_idx)
    if description:
        room["descriptions"] = (room.get("descriptions", []) + [description])[-5:]
    register_semantic_frontiers(room, frontiers_in_view, frame_idx)
    mark_room_visited(memory, room_id)

    for obj in visible_objects:
        obj_label = str(obj).strip().lower()
        if not obj_label:
            continue
        room["objects"].setdefault(obj_label, [])
        room["objects"][obj_label].append(frame_idx)

    save_nomap_space_memory(session_id, memory)
    return memory


def format_nomap_memory_for_prompt(memory: Dict[str, Any]) -> Dict[str, Any]:
    compact_rooms = {}
    for room_id, room in memory.get("rooms", {}).items():
        frontiers = []
        for frontier in _ensure_room_schema(room).get("frontiers", [])[-8:]:
            frontiers.append(
                {
                    "frontier_id": frontier.get("frontier_id"),
                    "type": frontier.get("type"),
                    "description": frontier.get("description"),
                    "observations": frontier.get("observations", [])[-5:],
                    "semantic_beyond": frontier.get("semantic_beyond", {}),
                    "explored": frontier.get("explored", False),
                }
            )
        compact_rooms[room_id] = {
            "room_type": room.get("room_type", "unknown"),
            "objects": {label: frames[-5:] for label, frames in room.get("objects", {}).items()},
            "representative_frames": room.get("representative_frames", [])[-5:],
            "descriptions": room.get("descriptions", [])[-3:],
            "frontiers": frontiers,
            "explored": memory.get("rooms_explored", {}).get(room_id, False),
            "visited": room_id in memory.get("visited_rooms", []),
        }
    return {
        "rooms": compact_rooms,
        "transitions": memory.get("transitions", [])[-10:],
        "current_room": memory.get("current_room"),
        "visited_rooms": memory.get("visited_rooms", []),
        "rooms_explored": memory.get("rooms_explored", {}),
    }


def format_scene_understanding_context(
    memory: Dict[str, Any],
    previous_action: str = "",
) -> str:
    current_room_id = memory.get("current_room")
    rooms = memory.get("rooms", {})
    if not current_room_id or current_room_id not in rooms:
        action_text = previous_action or "no previous action"
        return f"No reliable room memory yet. Previous action: {action_text}."

    room = _ensure_room_schema(rooms[current_room_id])
    room_type = room.get("room_type", "unknown")
    objects = sorted(room.get("objects", {}).keys())
    recent_objects = objects[-12:]
    object_text = ", ".join(recent_objects) if recent_objects else "no stable objects yet"
    descriptions = room.get("descriptions", [])[-2:]
    description_text = "; ".join(descriptions) if descriptions else "no recent room description"

    frontier_bits = []
    for frontier in room.get("frontiers", [])[-4:]:
        if frontier.get("explored"):
            continue
        observations = frontier.get("observations") or []
        obs = observations[-1] if observations else [None, 0]
        location = "center" if len(obs) >= 2 and int(obs[1]) == 0 else "left" if len(obs) >= 2 and int(obs[1]) < 0 else "right"
        beyond = frontier.get("semantic_beyond") or {}
        beyond_room = beyond.get("room_type", "unknown")
        beyond_objects = ", ".join((beyond.get("objects") or [])[:6]) or "unknown objects"
        frontier_bits.append(
            f"{frontier.get('type', 'frontier')} at image-{location} toward {beyond_room}, with {beyond_objects} beyond it"
        )
    frontier_text = "; ".join(frontier_bits) if frontier_bits else "no reliable unexplored frontiers remembered in this room"
    return (
        f"Before this frame, the agent was believed to be in {current_room_id} ({room_type}). "
        f"Recent current-room objects include {object_text}. "
        f"Recent room descriptions: {description_text}. "
        f"Remembered semantic frontiers from this room: {frontier_text}. "
        f"Use this only to decide whether the current image is still the same room or a genuinely new physical space."
    )


def format_nomap_memory_as_text(memory: Dict[str, Any], boid_context: Optional[Dict[str, Any]] = None) -> str:
    rooms = memory.get("rooms", {})
    current_room_id = memory.get("current_room")
    if not rooms:
        return "No rooms have been explored yet."

    visited = set(memory.get("visited_rooms", []))
    explored_map = memory.get("rooms_explored", {})
    lines = ["Explored rooms:"]
    for room_id, room in rooms.items():
        if room_id == current_room_id:
            marker = "current"
        elif room_id in visited:
            marker = "visited"
        else:
            marker = "known"
        room_type = room.get("room_type", "unknown")
        search_status = "fully searched" if explored_map.get(room_id) else "partially searched"
        objects = sorted(room.get("objects", {}).keys())
        descriptions = room.get("descriptions", [])[-2:]
        object_text = ", ".join(objects) if objects else "no reliable object list"
        desc_text = "; ".join(descriptions) if descriptions else "no description"
        frontiers = _ensure_room_schema(room).get("frontiers", [])
        frontier_bits = []
        for frontier in frontiers[-4:]:
            status = "explored" if frontier.get("explored") else "unexplored"
            beyond = frontier.get("semantic_beyond") or {}
            beyond_room = beyond.get("room_type", "unknown")
            beyond_objects = ", ".join((beyond.get("objects") or [])[:5]) or "unknown objects"
            observations = frontier.get("observations") or []
            obs_text = ", ".join(f"({obs[0]},{obs[1]})" for obs in observations[-3:] if len(obs) >= 2) or "no observations"
            frontier_bits.append(
                f"{frontier.get('type', 'frontier')} obs={obs_text} "
                f"->{beyond_room} seeing {beyond_objects} ({status})"
            )
        frontier_text = "; ".join(frontier_bits) if frontier_bits else "no semantic frontiers"
        lines.append(
            f"- {room_id} ({room_type}, {marker}, {search_status}): objects={object_text}. "
            f"Frontiers: {frontier_text}. Notes: {desc_text}."
        )

    transitions = memory.get("transitions", [])[-5:]
    if transitions:
        lines.append("Recent room transitions:")
        for tr in transitions:
            via = tr.get("via", "walk")
            lines.append(f"- frame {tr.get('frame')}: {tr.get('from')} -> {tr.get('to')} via {via}")

    current_room = rooms.get(current_room_id) if current_room_id else None
    if current_room:
        objects = sorted(current_room.get("objects", {}).keys())
        object_text = ", ".join(objects) if objects else "no reliable object list"
        lines.append(f"Current room: {current_room_id}; objects here: {object_text}.")

    if boid_context:
        lines.append(
            f"BOID state: stage={boid_context.get('pipeline_stage')}, "
            f"desire={boid_context.get('desire')}, intention={boid_context.get('intention')}"
        )

    return "\n".join(lines)


def find_nomap_revisit_target(memory: Dict[str, Any], target_type: str, target_name: str) -> Optional[Dict[str, Any]]:
    target_type = str(target_type or "").strip().lower()
    target_name = normalize_nomap_object_label(target_name)
    if not target_name:
        return None

    rooms = memory.get("rooms", {})
    if target_type == "room":
        for room_id, room in rooms.items():
            room_type = normalize_nomap_object_label(room.get("room_type", "unknown"))
            if target_name in {normalize_nomap_object_label(room_id), room_type}:
                frames = room.get("representative_frames", [])
                if frames:
                    return {
                        "target_type": "room",
                        "target_name": target_name,
                        "room_id": room_id,
                        "frame": int(frames[-1]),
                    }
        return None

    if target_type == "object":
        best_match = None
        for room_id, room in rooms.items():
            for object_label, frames in room.get("objects", {}).items():
                normalized_label = normalize_nomap_object_label(object_label)
                if target_name == normalized_label or target_name in normalized_label or normalized_label in target_name:
                    if frames:
                        frame = int(frames[-1])
                        if best_match is None or frame > best_match["frame"]:
                            best_match = {
                                "target_type": "object",
                                "target_name": target_name,
                                "matched_object": object_label,
                                "room_id": room_id,
                                "frame": frame,
                            }
        return best_match

    return None
