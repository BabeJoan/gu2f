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


VALID_DIRECTIONS = [
    "left",
    "front-left",
    "front",
    "front-right",
    "right",
    "behind",
    "not-visible"
]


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
        f"you are given an image where the camera is the reference point.\n",
        f"Question: If the {target} is visible, where is it relative to the camera?\n",
        f"Answer with exactly one of {options}."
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
    if "front" in a and "left" in a:
        return "front-left"
    if "front" in a and "right" in a:
        return "front-right"
    if "behind" in a or "back" in a or "rear" in a:
        return "behind"
    if "front" in a or "center" in a or "straight" in a:
        return "front"
    if "left" in a:
        return "left"
    if "right" in a:
        return "right"
    if "not visible" in a or "invisible" in a or "cannot see" in a:
        return "not-visible"

    return "not-visible"