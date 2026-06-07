from __future__ import annotations

import base64
import io
import os
import imageio.v2 as imageio
import numpy as np
import time

from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from typing import Any, Dict, Optional


from src.model_zoo import load_model

from src.io import init_csv_log, append_csv_log
from src.session_paths import get_session_dirs
from src.policy import default_policy, scene_graph_policy, search_adaptive_policy, nomap_policy

import torch


app = FastAPI(title="VLM Server")


MODEL = load_model("qwen3_vl_4b")
STEP_COUNTERS = {}

LOG_ROOT = os.path.join("experiments")


class ActRequest(BaseModel):
    session_id: str
    target: str
    image_base64: str
    depth_base64: Optional[str] = None
    depth_image_base64: Optional[str] = None



class ActResponse(BaseModel):
    action: str
    raw_vis_answer: Optional[str] = None
    raw_dir_answer: Optional[str] = None


class EpisodeLogRequest(BaseModel):
    session_id: str
    config: Dict[str, Any] = {}
    map_image_base64: Optional[str] = None


def decode_base64_to_rgb(b64: str):
    image_bytes = base64.b64decode(b64)
    buf = io.BytesIO(image_bytes)
    img = imageio.imread(buf)
    if img.shape[-1] == 4:
        img = img[:, :, :3]
    return img


def decode_base64_to_depth(b64: str):
    image_bytes = base64.b64decode(b64)
    buf = io.BytesIO(image_bytes)
    if image_bytes.startswith(b"\x93NUMPY"):
        depth = np.load(buf)
    else:
        depth = imageio.imread(buf)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    return np.asarray(depth)


def get_session_log_path(session_id: str) -> str:
    # one CSV per session
    return os.path.join(LOG_ROOT, f"{session_id}.csv")


def ensure_session_log(csv_path: str) -> None:
    if not os.path.exists(csv_path):
        init_csv_log(csv_path)


def get_csv_row_count(csv_path: str) -> int:
    if not os.path.exists(csv_path):
        return 0
    with open(csv_path, newline="") as csvfile:
        rows = sum(1 for _ in csvfile)
    return max(0, rows - 1)


def next_step_index(session_id: str) -> int:
    session_dir = os.path.join(LOG_ROOT, session_id)
    csv_path = os.path.join(session_dir, "run.csv")
    existing_rows = get_csv_row_count(csv_path)

    if session_id not in STEP_COUNTERS:
        STEP_COUNTERS[session_id] = existing_rows
    elif STEP_COUNTERS[session_id] > existing_rows:
        # if log file was recreated or truncated, re-sync from file
        STEP_COUNTERS[session_id] = existing_rows

    STEP_COUNTERS[session_id] += 1
    return STEP_COUNTERS[session_id]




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

    # Save per-session scene graph JSON alongside the run log.
    #save_scene_graph(session_id)



@app.post("/act", response_model=ActResponse)
def act(request: ActRequest, background: BackgroundTasks) -> ActResponse:
    """
    VLM-based navigation with action sequences

    - Check for pending actions in sequence first
    - If no pending actions, perform visibility check
    - If visible, use build_direction_prompt to get action sequence
    - If not visible, use build_search_direction_prompt to get action sequence
    - Execute actions from sequence sequentially
    """
    
    torch.cuda.empty_cache()
    # 1. decode image
    rgb = decode_base64_to_rgb(request.image_base64)
    depth_b64 = request.depth_base64 or request.depth_image_base64

    depth_cache = {"loaded": False, "value": None}

    def get_depth_if_needed():
        if depth_cache["loaded"]:
            return depth_cache["value"]
        depth_cache["loaded"] = True
        if not depth_b64:
            print("[DEBUG][Depth] move_forward requested depth, but request has no depth payload")
            return None
        depth = decode_base64_to_depth(depth_b64)
        depth_cache["value"] = depth
        finite_depth = depth[np.isfinite(depth)]
        if finite_depth.size:
            print(
                f"[DEBUG][Depth] decoded depth for move_forward: "
                f"shape={depth.shape} dtype={depth.dtype} "
                f"min={float(np.min(finite_depth)):.4f} max={float(np.max(finite_depth)):.4f}"
            )
        else:
            print(f"[DEBUG][Depth] decoded depth for move_forward: shape={depth.shape} dtype={depth.dtype} finite=0")
        return depth

    t0 = time.perf_counter()

    action, dir_label, vis_answer, yes_no, dir_answer = nomap_policy(
        request.session_id,
        request.target,
        rgb,
        MODEL,
        depth_provider=get_depth_if_needed,
    )
    #action, dir_label, vis_answer, yes_no, dir_answer = scene_graph_policy(request.session_id, request.target, rgb, MODEL)
    #scene_graph_str, global_graph = sgg_policy(request.session_id, request.target, rgb, MODEL)

    inference_ms = (time.perf_counter() - t0) * 1000.0

    # 4. logging (background)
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

    # 5. return action and optional raw VLM text for debugging/UI
    return ActResponse(
        action=action,
        raw_vis_answer=vis_answer or None,
        raw_dir_answer=dir_answer or None,
    )    


