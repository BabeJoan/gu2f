"""
run.py

Implements a single streaming session over a directory of images.

    frame -> prompt -> model -> answer (normalized) -> action policy -> next frame

"""

from __future__ import annotations
import os
from typing import Any, Dict, Optional

from .model_zoo import load_model
from .prompts import (
    build_visibility_prompt,
    build_direction_prompt,
    build_search_direction_prompt,
    normalize_yes_no,
    normalize_direction,
)

from .policy import init_nav_state, policy_step
from .io import (
    list_frames,
    init_csv_log,
    append_csv_log,
    write_summary_json
)


_LABELS = ["left","front-left","front","front-right","right","behind","not-visible"]



def run_stream_session(
        frames_dir: str,
        target_object: str,
        model_name: str,
        max_turns: int = 200,
        output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    runs a streaming session over a directory of images.
    
    Args:
        frames_dir: directory containing frames [jpg/png].
        target_object: name of the target object to search for.
        model_name: identifier used by model_zoo.load_model().
        max_turns: maximum frames/actions before forcing termination.
        output_dir: optional directory to save logs and outputs.
    
    Returns:
        summary 
        {
            "success": bool,
            "frames_to_success" int or None,
            "label_hist" {label: count, ...}
        }
    """
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    csv_log_path = os.path.join(output_dir, "run.csv")
    init_csv_log(csv_log_path)

    summary_path = os.path.join(output_dir, "summary.json")

    # load model
    model = load_model(model_name)


    # prepare prompts
    vis_prompt_fn = build_visibility_prompt
    dir_prompt_fn = build_direction_prompt
    search_dir_prompt_fn = build_search_direction_prompt
    # initialize nav state
    state = init_nav_state()

    # load frames
    frames = list_frames(frames_dir)
    if len(frames) == 0:
        raise ValueError(f"No frames found in directory '{frames_dir}'.")

    label_hist = {label: 0 for label in _LABELS}


    # ----------
    # main loop
    # ----------
    success = False
    frames_to_success = None

    for step_idx, frame_path in enumerate(frames):

        if step_idx >= max_turns:
            print(f"[INFO] Reached max turns ({max_turns}). Ending session.")
            break

        vis_prompt = vis_prompt_fn(target_object)
        raw_vis = model.infer(frame_path, vis_prompt)
        raw_vis_answer = raw_vis.get("answer", "")
        yesno = normalize_yes_no(raw_vis_answer)

        # if visible, ask for direction
        if yesno == "yes":
            dir_prompt = dir_prompt_fn(target_object)
            raw_dir = model.infer(frame_path, dir_prompt)
            raw_dir_answer = raw_dir.get("answer", "")
            direction = normalize_direction(raw_dir_answer)
        else:
            dir_prompt = search_dir_prompt_fn(target_object)
            raw_dir = model.infer(frame_path, dir_prompt)
            raw_dir_answer = raw_dir.get("answer", "")
            direction = normalize_direction(raw_dir_answer)
        
        label_hist[direction] += 1


        # Action policy step
        action = policy_step(direction, state)
        print("VLM direction:", direction, " -> policy action:", action)


        # log frame results
        append_csv_log(
            csv_log_path,
            {
                "frame": os.path.basename(frame_path),
                "label": direction,
                "action": action,
                "raw_vis_answer": raw_vis_answer,
                "norm_vis_answer": yesno,
                "raw_dir_answer": raw_dir_answer,
                "norm_dir_answer": direction,
            }
        )

        if action == "stop":
            success = True
            frames_to_success = step_idx + 1 
            print(f"[INFO] Target found and 'stop' action taken at step {step_idx}.")
            break
    
    summary = {
        "success": success,
        "frames_to_success": frames_to_success,
        "label_hist": label_hist,
        "frames_total": len(frames),
    }
    write_summary_json(summary_path, summary)

    return summary

