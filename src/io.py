"""
io.py

utility functions for:
    - listing image frames from a directory.
    - reading/writing CSV logs.
    - writing summary JSON files.
"""

from __future__ import annotations
import csv
import json
import os
from typing import Any, Dict, List, Optional


def list_frames(frame_dir: str, suffixes=(".jpg", ".png", ".jpeg")) -> List[str]:
    """
    return a sorted list of frame paths in frame_dir.
    only include files with allowed suffixes.
    
    sorted in lexicographical order.
    """
    if not os.path.isdir(frame_dir):
        raise ValueError(f"frame_dir '{frame_dir}' is not a valid directory.")
    
    frames = [
        os.path.join(frame_dir, f)
        for f in os.listdir(frame_dir)
        if f.lower().endswith(suffixes)
    ]
    frames.sort()
    return frames


def init_csv_log(csv_path: str) -> None:
    """
    creates a CSV log file with header.
    """

    header= ["frame", "label", "action", "raw_vis_answer","norm_vis_answer", "raw_dir_answer", "norm_dir_answer", "inference_ms"]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    with open(csv_path, mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)


def append_csv_log(csv_path: str, row: Dict[str, Any]) -> None:
    """
    appends a row to the CSV log file.
    """

    with open(csv_path, mode="a", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            row.get("frame"),
            row.get("label"),
            row.get("action"),
            row.get("raw_vis_answer"),
            row.get("norm_vis_answer"),
            row.get("raw_dir_answer"),
            row.get("norm_dir_answer"),
            row.get("inference_ms"),
        ])


def write_summary_json(json_path: str, summary: Dict[str, Any]) -> None:
    """
    writes a summary JSON file.
    """

    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    with open(json_path, mode="w") as jsonfile:
        json.dump(summary, jsonfile, indent=2)