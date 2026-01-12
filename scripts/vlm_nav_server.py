from __future__ import annotations

import base64
import io
import os
import imageio.v2 as imageio
import numpy as np
import time

from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from typing import Optional


from src.model_zoo import load_model
from src.prompts import (
    build_visibility_prompt,
    build_direction_prompt,
    build_search_direction_prompt,
    build_scene_graph_prompt,
    normalize_yes_no,
    normalize_direction,
    extract_scene_graph_from_response,
    GlobalSceneGraph,
    extract_direction_block,
)
from src.policy import init_nav_state, policy_step, policy_step_original
from src.io import init_csv_log, append_csv_log


app = FastAPI(title="VLM Server")


MODEL = load_model("qwen3_vl_2b")
SESSION_STATES = {}
STEP_COUNTERS = {}
SCENE_GRAPHS = {}  # Global scene graph per session: session_id -> GlobalSceneGraph
ACTION_HISTORIES = {}  # Action history per session: List[Action]

# Rotation constants
TURN_ANGLE_DEGREES = 30.0  # Each turn_left/turn_right rotates 30 degrees
FULL_ROTATION_STEPS = 12  # 360 / 30 = 12 steps for full rotation

LOG_ROOT = os.path.join("experiments")



class ActRequest(BaseModel):
    session_id: str
    target: str
    image_base64: str
    use_original_policy: bool = False# set True to use baseline policy



class ActResponse(BaseModel):
    action: str


def get_nav_state(session_id: str):
    if session_id not in SESSION_STATES:
        SESSION_STATES[session_id] = init_nav_state()
    return SESSION_STATES[session_id]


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


def get_action_history(session_id: str) -> list[str]:
    """Get the action history for a session."""
    return ACTION_HISTORIES.get(session_id, [])


def record_action(session_id: str, action: str) -> None:
    """Record an action to the session's action history."""
    if session_id not in ACTION_HISTORIES:
        ACTION_HISTORIES[session_id] = []
    ACTION_HISTORIES[session_id].append(action)


def calculate_rotation_angle(action_history: list[str], lookback_steps: int = 20) -> tuple[int, int]:
    """
    Calculate net rotation angle from recent action history.
    
    Args:
        action_history: List of actions
        lookback_steps: How many recent steps to consider (default: 20)
    
    Returns:
        Tuple of (left_turns, right_turns) in the recent history
    """
    recent_actions = action_history[-lookback_steps:] if len(action_history) > lookback_steps else action_history
    
    left_turns = sum(1 for a in recent_actions if a == "turn_left")
    right_turns = sum(1 for a in recent_actions if a == "turn_right")
    
    return left_turns, right_turns


def has_completed_full_rotation(action_history: list[str], lookback_steps: int = 20) -> tuple[bool, str]:
    """
    Check if agent has rotated 360 degrees in the same direction.
    
    Args:
        action_history: List of actions
        lookback_steps: How many recent steps to consider
    
    Returns:
        Tuple of (has_rotated_full, direction) where direction is "left", "right", or "mixed"
    """
    left_turns, right_turns = calculate_rotation_angle(action_history, lookback_steps)
    
    # Check if rotated full circle in one direction
    if left_turns >= FULL_ROTATION_STEPS and right_turns < left_turns // 2:
        return True, "left"
    elif right_turns >= FULL_ROTATION_STEPS and left_turns < right_turns // 2:
        return True, "right"
    
    # Check net rotation (left - right)
    net_rotation_steps = abs(left_turns - right_turns)
    if net_rotation_steps >= FULL_ROTATION_STEPS:
        dominant_direction = "left" if left_turns > right_turns else "right"
        return True, dominant_direction
    
    return False, "none"


def decode_base64_to_rgb(b64: str):
    image_bytes = base64.b64decode(b64)
    buf = io.BytesIO(image_bytes)
    img = imageio.imread(buf)
    if img.shape[-1] == 4:
        img = img[:, :, :3]
    return img


def get_session_log_path(session_id: str) -> str:
    # one CSV per session
    return os.path.join(LOG_ROOT, f"{session_id}.csv")


def ensure_session_log(csv_path: str) -> None:
    if not os.path.exists(csv_path):
        init_csv_log(csv_path)


def next_step_index(session_id: str) -> int:
    STEP_COUNTERS[session_id] = STEP_COUNTERS.get(session_id, 0) + 1
    return STEP_COUNTERS[session_id]


def get_session_dirs(session_id: str) -> tuple[str, str, str]:
    """
    Returns (session_dir, images_dir, csv_path) and ensures dirs exist.
    """
    session_dir = os.path.join(LOG_ROOT, session_id)
    images_dir = os.path.join(session_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    csv_path = os.path.join(session_dir, "run.csv")
    if not os.path.exists(csv_path):
        init_csv_log(csv_path)

    return session_dir, images_dir, csv_path


def log_step_async(
    session_id: str,
    step_idx: int,
    rgb,
    direction_label: str,
    action: str,
    raw_vis_answer: str,
    norm_vis_answer: Optional[str],
    raw_dir_answer: str,
    inference_ms: float,
) -> None:
    """
    Background logging:
      - save frame as PNG under experiments/<session_id>/images/
      - append row to experiments/<session_id>/run.csv
    """
    _, images_dir, csv_path = get_session_dirs(session_id)

    # Save image
    img_path = os.path.join(images_dir, f"frame_{step_idx:04d}.png")
    imageio.imwrite(img_path, rgb)

    # Append CSV log
    append_csv_log(
        csv_path,
        {
            "frame": step_idx,  # step index as "frame" id
            "label": direction_label,
            "action": action,
            "raw_vis_answer": raw_vis_answer,
            "norm_vis_answer": norm_vis_answer or "",
            "raw_dir_answer": raw_dir_answer,
            "norm_dir_answer": direction_label,
            "inference_ms": inference_ms,
        },
    )



@app.post("/act", response_model=ActResponse)
def act(request: ActRequest, background: BackgroundTasks) -> ActResponse:

    # 1. decode image
    rgb = decode_base64_to_rgb(request.image_base64)

    t0 = time.perf_counter()


    # 2. visibility question
    vis_prompt = build_visibility_prompt(request.target)
    vis_out = MODEL.infer(rgb, vis_prompt)
    vis_answer = vis_out.get("answer", "")
    yes_no = normalize_yes_no(vis_answer)
    visible = yes_no == "yes"

    # 2.5. Build scene graph from current observation (active construction)
    # This happens every step to continuously accumulate scene knowledge
    #sg_prompt = build_scene_graph_prompt(request.target)
    #sg_out = MODEL.infer(rgb, sg_prompt)
    #sg_answer = sg_out.get("answer", "")

        # --- Save raw VLM response for debugging ---
#    debug_dir = "vlm_debug"  # you can change the folder
#    os.makedirs(debug_dir, exist_ok=True)
#
#    timestamp = int(time.time() * 1000)
 #   filename = f"{debug_dir}/scene_graph_response_{request.session_id}_{timestamp}.txt"
#
#    with open(filename, "w", encoding="utf-8") as f:
#        f.write(sg_answer or "")
#
#    print(f"[DEBUG] Scene graph raw response saved to {filename}")
#
 #   print(f"[DEBUG] Scene graph VLM response: {sg_answer if sg_answer else 'None'}")
    
    #local_scene_graph = extract_scene_graph_from_response(sg_answer)
    
    # Get action history for merging
    action_history = get_action_history(request.session_id)
    
    # Update global scene graph with new observation
    #if local_scene_graph:
    #    update_scene_graph(request.session_id, local_scene_graph, action_history)
    #    print(f"[DEBUG] Updated scene graph from current observation for session {request.session_id}")
    #    print(f"[DEBUG] Scene graph now has {len(local_scene_graph.nodes)} nodes and {len(local_scene_graph.edges)} edges")
    #else:
    #    print(f"[WARN] Failed to extract scene graph from VLM response for session {request.session_id}")

    # 3. direction question + action selection
    if visible:
 #       # target is visible: still query for logging, but action is stop
        dir_prompt = build_direction_prompt(request.target)
        dir_out = MODEL.infer(rgb, dir_prompt)
        dir_answer = dir_out.get("answer", "")
        dir_label = normalize_direction(dir_answer)

#        action = "stop"
        # Record stop action
#        record_action(request.session_id, action)
        if dir_label != "not-visible":
#            # verified visible
            action = "stop"
            record_action(request.session_id, action)
        else:
#            # treat as not visible → enter search policy
            visible = False  # for clarity, mark as not visible

    # 2.6 Visibility check using local scene graph
 #   if visible:
 #       dir_label = "not-visible"  # default
 #       if local_scene_graph and local_scene_graph.nodes:
 #           # Search for a node that matches the target
 #           matched_node = None
 #           for node in local_scene_graph.nodes.values():
 #               if request.target.strip().lower() in node.label.lower():
 #                   matched_node = node
 #                   break
#
 #           if matched_node:
  #              visible = True
   #             # Set direction label from node's position
    #            if matched_node.position:
     #               # Convert position tuple (x,y) or string like "front_left" to VALID_DIRECTIONS
      #              if isinstance(matched_node.position, tuple):
       #                 x, y = matched_node.position
        #                if y > 0:
         #                   if x < 0:
          #                      dir_label = "front_left"
           #                 elif x > 0:
            #                    dir_label = "front_right"
             #               else:
              #                  dir_label = "front"
               #         else:
                #            if x < 0:
                 #               dir_label = "left"
                  #          elif x > 0:
                   #             dir_label = "right"
                    #        else:
                     #           dir_label = "front"  # fallback
                    #elif isinstance(matched_node.position, str):
                    #    dir_label = normalize_direction(matched_node.position)
               # else:
               #     dir_label = "front"  # fallback

                # Stop immediately
           #     action = "stop"
            #    record_action(request.session_id, action)
            #else:
           #     visible = False
           #     dir_label = "not-visible"
       # else:
       #     visible = False
       #     dir_label = "not-visible"

     #   print(f"[DEBUG] Target '{request.target}' visible? {visible}, dir_label: {dir_label}, action: {action if visible else 'TBD'}")

    
    if not visible:
        # target not visible
        if request.use_original_policy:
            # baseline policy: don't query search prompt, keep label as not-visible
            dir_answer = ""
            dir_label = "not-visible"
            state = get_nav_state(request.session_id)
            action = policy_step_original(dir_label, state)
            # Record action
            record_action(request.session_id, action)
        else:
            # ask for most promising direction and follow VLM-guided policy
            # Get accumulated scene graph for this session (already updated above)
 #           global_scene_graph = get_scene_graph(request.session_id)
            
            # Check for full rotation
            has_rotated_full, rotation_direction = has_completed_full_rotation(action_history)
            
            if has_rotated_full:
                print(f"[DEBUG] Agent has completed full 360° rotation ({rotation_direction} direction)")
            
            dir_prompt = build_search_direction_prompt(
                request.target,
                action_history=action_history if action_history else None,
                has_rotated_full=has_rotated_full,
                rotation_direction=rotation_direction
            )
            dir_out = MODEL.infer(rgb, dir_prompt)
            
            dir_answer = dir_out.get("answer", "")
            print(f"[DEBUG] Raw VLM answer: {dir_answer}")   # <-- 打印原始回答
            
            # Note: Scene graph is already updated above from the dedicated scene graph prompt
            # No need to extract from direction response anymore
            dir_direction = extract_direction_block(dir_answer)
            dir_label = normalize_direction(dir_direction)
            print(f"[DEBUG] Normalized direction label: {dir_label}")  # <-- 打印映射后的方向

            state = get_nav_state(request.session_id)
            action = policy_step(dir_label, state)
            print(f"[DEBUG] Policy action: {action}")  # <-- 打印 policy 输出动作
            
            # Record action to history (after determining the action)
            record_action(request.session_id, action)

    inference_ms = (time.perf_counter() - t0) * 1000.0

    # 5. logging (background)
    step_idx = next_step_index(request.session_id)
    background.add_task(
        log_step_async,
        request.session_id,
        step_idx,
        rgb,
        dir_label,
        action,
        vis_answer,
        yes_no,
        dir_answer,
        inference_ms,
    )


    # 6. return action
    return ActResponse(action=action)    




