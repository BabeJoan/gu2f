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
    normalize_yes_no,
    normalize_direction,
)
from src.policy import init_nav_state, policy_step, policy_step_original
from src.io import init_csv_log, append_csv_log


app = FastAPI(title="VLM Server")


MODEL = load_model("qwen_vl_2b")
SESSION_STATES = {}
STEP_COUNTERS = {}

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

    # 3. direction question + action selection
    if visible:
        # target is visible: still query for logging, but action is stop
        dir_prompt = build_direction_prompt(request.target)
        dir_out = MODEL.infer(rgb, dir_prompt)
        dir_answer = dir_out.get("answer", "")
        dir_label = normalize_direction(dir_answer)
        action = "stop"
    else:
        # target not visible
        if request.use_original_policy:
            # baseline policy: don't query search prompt, keep label as not-visible
            dir_answer = ""
            dir_label = "not-visible"
            state = get_nav_state(request.session_id)
            action = policy_step_original(dir_label, state)
        else:
            # ask for most promising direction and follow VLM-guided policy
            dir_prompt = build_search_direction_prompt(request.target)
            dir_out = MODEL.infer(rgb, dir_prompt)
            
            dir_answer = dir_out.get("answer", "")
            print(f"[DEBUG] Raw VLM answer: {dir_answer}")   # <-- 打印原始回答
            dir_label = normalize_direction(dir_answer)
            print(f"[DEBUG] Normalized direction label: {dir_label}")  # <-- 打印映射后的方向

            state = get_nav_state(request.session_id)
            action = policy_step(dir_label, state)
            print(f"[DEBUG] Policy action: {action}")  # <-- 打印 policy 输出动作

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




