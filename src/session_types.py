"""
session_types.py

Types dataclasses for:
    - session configuration (what to run)
    - per-step / per-frame logs
    - session-level summary

these are convenience types for clearer interfaces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Literal



Mode = Literal["offline_stream", "habitat_nav"]

Action = Literal[
    "turn_left", 
    "turn_right", 
    "move_forward",
    "look_up",
    "look_down", 
    "stop", 
    "idle"]

DirectionLabel = Literal[
    "left",
    "front_left",
    "front",
    "front_right",
    "right",
    "behind",
    "not-visible",
]


# ------------------------------------
# session configuration
# ------------------------------------

@dataclass
class SessionConfig:
    """
    generic navigation / reasoning session configuration.
    
    supports two primary modes:
        - offline: iterate over a directory of images.
        - habitat_nav: run closed-loop in habitat-sim.

    fields:
        mode:        'offline' or 'habitat_nav'.
        target:      name of the object to search for.
        model_name:  identifier used by model_zoo.load_model().
        max_steps:   maximum frames/actions before forcing termination.

        frames_dir:  (offline) directory containing frames [jpg/png].
        scene_path:    for habitat_nav. path to Habitat scene file
        out_dir:  optional directory to save logs and outputs.    
    """
    mode: Mode
    target: str
    model_name: str = "qwen2_vl_2b"
    max_steps: int = 20

    frames_dir: Optional[str] = None  # for offline
    scene_path: Optional[str] = None  # for habitat_nav

    out_dir: Optional[str] = None 


# ------------------------------------
# per-step logging
# ------------------------------------

@dataclass
class StepLog:
    """
    log entry for a single step/frame in the session.
    
    fields:
        step_index:             0-based index of the step/frame.
        frame_id:               identifier of the observation.
        direction_label:        normalized direction label.
        action:                 the action taken at this step.
        raw_answer_visibility:  raw text from VLM for visibility question
        raw_answer_direction:   raw text from VLM for direction question (if asked)
        extra:                  optional dict for additional debug info.
    """
    step_index: int
    frame_id: str
    direction_label: DirectionLabel
    action: Action
    raw_answer_visibility: str
    raw_answer_direction: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)




# ------------------------------------
# session-level summary
# ------------------------------------

@dataclass
class SessionSummary:
    """
    high-level summary of a single session (offline or Habitat).

    fields:
        success:              did the agent issue 'stop' (or otherwise succeed)?
        steps:                number of steps executed
        frames_to_success:    step index of first success (1-based), or None
        label_histogram:      counts per direction label
        mode:                 'offline_stream' or 'habitat_nav'
        target:               object of interest
        model_name:           model used
        scene_path:           Habitat scene (if applicable)
        frames_dir:           frames folder (if applicable)
        extra:                optional dict for additional metrics (e.g., SPL)
    """
    success: bool
    steps: int
    frames_to_success: Optional[int]
    label_histogram: Dict[str, int]

    mode: Mode
    target: str
    model_name: str

    scene_path: Optional[str] = None
    frames_dir: Optional[str] = None

    extra: Dict[str, Any] = field(default_factory=dict)



# ------------------------------------
# collections
# ------------------------------------

@dataclass
class SessionRun:
    """container for a full session run."""
    config: SessionConfig
    steps: List[StepLog]
    summary: SessionSummary