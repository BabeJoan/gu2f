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
    "front_left",
    "front",
    "front_right",
    "right",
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
def build_search_direction_prompt(target: str) -> str:
    """
    Prompt template for VLM to infer likely direction of a target object when it is not visible.
    The model should reason semantically from the scene context, but **must only output one of the allowed directions**.
    """
    target = target.strip().lower()
    options = ".".join(VALID_DIRECTIONS)
    #options = ["left", "front_left", "front", "front_right", "right", "not-visible"]

    prompt = f"""
            You are given an image from a first-person view. The target object '{target}' is NOT currently visible in the image.
            Based on semantic reasoning about the scene (room layout, visible surroundings), infer the most likely direction relative to the camera.

            **Instructions**:
            - Choose the MOST LIKELY direction where the object could be.
            - Output ONLY the NUMBER of the option.
            - Do NOT write explanations or letters.
            - Options:
            1. left
            2. front_left
            3. front
            4. front_right
            5. right

            Now, answer with the NUMBER of the most likely direction:
            """
    return prompt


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
    if "front" in a and "left" or "2" in a:
        return "front_left"
    if "front" in a and "right" or "4" in a:
        return "front_right"
    if "front" in a or "center" in a or "straight" in a or "3" in a:
        return "front"
    if "left" or "1" in a:
        return "left"
    if "right" or "5" in a:
        return "right"
    
    if "behind" in a or "back" in a or "rear" in a:
        return "not-visible"
    if "not visible" in a or "invisible" in a or "cannot see" in a:
        return "not-visible"

    return "not-visible"