"""
metrics.py

minimal metrics for evaluating a streaming navigation session.

- success_at_stop: whether the agent ever issued 'stop'
- frames_to_success: index of first 'stop' action
- label histogram utilities
- aggregate summaries for batch runs

This is NOT a navigation benchmark, just session-level diagnostics.
"""

from __future__ import annotations
from typing import List, Dict, Any
import csv
import json


# ---------------------------------------------------------
# Basic per-session metrics
# ---------------------------------------------------------

def compute_success_from_csv(csv_path: str) -> Dict[str, Any]:
    """
    reads a run.csv (produced by run.py) and compute:
        - success (bool)
        - frames_to_success (int or None)
        - label_histogram (dict)
        - total_frames (int)

    CSV columns must include:
        frame, label, action, raw_answer_visibility, raw_answer_direction
    """
    label_hist: Dict[str, int] = {}
    frames_to_success = None
    success = False

    rows: List[Dict[str, str]] = []

    # read the CSV
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    for idx, row in enumerate(rows):
        label = row["label"]
        action = row["action"]

        # update histogram
        label_hist[label] = label_hist.get(label, 0) + 1

        # success condition
        if action == "stop" and not success:
            success = True
            frames_to_success = idx + 1  # 1-indexed

    return {
        "success": success,
        "frames_to_success": frames_to_success,
        "label_histogram": label_hist,
        "total_frames": len(rows),
    }


# ---------------------------------------------------------
# Batch-level utilities
# ---------------------------------------------------------

def aggregate_summaries(summary_paths: List[str]) -> Dict[str, Any]:
    """
    combine many summary.json files into a single aggregate report.

    returns:
        {
            "num_runs": int,
            "success_rate": float,
            "avg_frames_to_success": float or None,
            "label_histogram_total": {label: count, ...}
        }
    """
    num_runs = len(summary_paths)
    if num_runs == 0:
        return {
            "num_runs": 0,
            "success_rate": 0.0,
            "avg_frames_to_success": None,
            "label_histogram_total": {},
        }

    successes = 0
    total_frames_to_success = 0
    count_frames_to_success = 0
    global_hist: Dict[str, int] = {}

    for path in summary_paths:
        with open(path, "r") as f:
            s = json.load(f)

        # success
        if s.get("success", False):
            successes += 1

        # frames to success
        fts = s.get("frames_to_success")
        if fts is not None:
            total_frames_to_success += fts
            count_frames_to_success += 1

        # merge histograms
        hist = s.get("label_histogram", {})
        for k, v in hist.items():
            global_hist[k] = global_hist.get(k, 0) + v

    success_rate = successes / num_runs if num_runs > 0 else 0.0
    avg_fts = (
        total_frames_to_success / count_frames_to_success
        if count_frames_to_success > 0 else None
    )

    return {
        "num_runs": num_runs,
        "success_rate": success_rate,
        "avg_frames_to_success": avg_fts,
        "label_histogram_total": global_hist,
    }
