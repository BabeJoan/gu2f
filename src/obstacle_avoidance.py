from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable, Optional

import numpy as np

from src.nomap_config import get_nomap_config_value


DEPTH_GATE_FRONT_CROP = "front_crop"
DEPTH_GATE_FULL_IMAGE = "full_image"
DEPTH_GATE_FOOTPRINT = "footprint"
BLOCKED_FORWARD_SKIP = "skip"
BLOCKED_FORWARD_TURN_RETRY = "turn_retry"
VALID_DEPTH_GATE_MODES = {
    DEPTH_GATE_FRONT_CROP,
    DEPTH_GATE_FULL_IMAGE,
    DEPTH_GATE_FOOTPRINT,
}
VALID_BLOCKED_FORWARD_POLICIES = {
    BLOCKED_FORWARD_SKIP,
    BLOCKED_FORWARD_TURN_RETRY,
}


@dataclass(frozen=True)
class ObstacleAvoidanceConfig:
    forward_step_meters: float = 0.25
    forward_safety_buffer_meters: float = 0.00
    front_crop_width: float = 0.36
    front_crop_top: float = 0.55
    front_crop_bottom: float = 1.00
    footprint_crop_width: float = 0.62
    footprint_crop_top: float = 0.45
    footprint_crop_bottom: float = 1.00
    obstacle_percentile: int = 10

    @property
    def required_forward_clearance(self) -> float:
        return self.forward_step_meters + self.forward_safety_buffer_meters


DEFAULT_OBSTACLE_AVOIDANCE_CONFIG = ObstacleAvoidanceConfig()


def get_depth_gate_mode() -> str:
    mode = os.environ.get(
        "NOMAP_DEPTH_GATE",
        str(get_nomap_config_value("obstacle_avoidance", "depth_gate", DEPTH_GATE_FOOTPRINT)),
    ).strip().lower()
    if mode not in VALID_DEPTH_GATE_MODES:
        print(f"[WARN][NoMap][Depth] unknown depth gate mode={mode!r}; using footprint")
        return DEPTH_GATE_FOOTPRINT
    return mode


def get_blocked_forward_policy() -> str:
    policy = os.environ.get(
        "NOMAP_BLOCKED_FORWARD",
        str(get_nomap_config_value("obstacle_avoidance", "blocked_forward", BLOCKED_FORWARD_TURN_RETRY)),
    ).strip().lower()
    if policy not in VALID_BLOCKED_FORWARD_POLICIES:
        print(f"[WARN][NoMap][Depth] unknown blocked forward policy={policy!r}; using turn_retry")
        return BLOCKED_FORWARD_TURN_RETRY
    return policy


def normalize_depth_to_meters(depth: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if depth is None:
        return None

    depth_arr = np.asarray(depth)
    if depth_arr.ndim == 3:
        depth_arr = depth_arr[:, :, 0]
    depth_arr = depth_arr.astype(np.float32, copy=False)

    finite_values = depth_arr[np.isfinite(depth_arr)]
    if finite_values.size == 0:
        return None

    return depth_arr


def get_front_depth_crop(
    depth_m: np.ndarray,
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = depth_m.shape
    crop_width = max(1, int(width * config.front_crop_width))
    x0 = max(0, (width - crop_width) // 2)
    x1 = min(width, x0 + crop_width)
    y0 = min(height - 1, max(0, int(height * config.front_crop_top)))
    y1 = min(height, max(y0 + 1, int(height * config.front_crop_bottom)))
    return depth_m[y0:y1, x0:x1], (x0, x1, y0, y1)


def get_footprint_depth_crop(
    depth_m: np.ndarray,
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = depth_m.shape
    crop_width = max(1, int(width * config.footprint_crop_width))
    x0 = max(0, (width - crop_width) // 2)
    x1 = min(width, x0 + crop_width)
    y0 = min(height - 1, max(0, int(height * config.footprint_crop_top)))
    y1 = min(height, max(y0 + 1, int(height * config.footprint_crop_bottom)))
    return depth_m[y0:y1, x0:x1], (x0, x1, y0, y1)


def estimate_front_obstacle_distance(
    depth: Optional[np.ndarray],
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
) -> Optional[float]:
    depth_m = normalize_depth_to_meters(depth)
    if depth_m is None or depth_m.ndim != 2:
        return None

    front_depth, _ = get_front_depth_crop(depth_m, config)
    valid_depth = front_depth[np.isfinite(front_depth) & (front_depth > 0)]
    if valid_depth.size == 0:
        return None

    return float(np.percentile(valid_depth, config.obstacle_percentile))


def estimate_full_image_clearance_distance(depth: Optional[np.ndarray]) -> Optional[float]:
    depth_m = normalize_depth_to_meters(depth)
    if depth_m is None or depth_m.ndim != 2:
        return None

    valid_depth = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
    if valid_depth.size == 0:
        return None

    return float(np.min(valid_depth))


def estimate_footprint_clearance_distance(
    depth: Optional[np.ndarray],
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
) -> Optional[float]:
    depth_m = normalize_depth_to_meters(depth)
    if depth_m is None or depth_m.ndim != 2:
        return None

    footprint_depth, _ = get_footprint_depth_crop(depth_m, config)
    valid_depth = footprint_depth[np.isfinite(footprint_depth) & (footprint_depth > 0)]
    if valid_depth.size == 0:
        return None

    return float(np.min(valid_depth))


def estimate_depth_gate_clearance_distance(
    depth: Optional[np.ndarray],
    mode: Optional[str] = None,
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
) -> Optional[float]:
    gate_mode = mode or get_depth_gate_mode()
    if gate_mode == DEPTH_GATE_FRONT_CROP:
        return estimate_front_obstacle_distance(depth, config)
    if gate_mode == DEPTH_GATE_FULL_IMAGE:
        return estimate_full_image_clearance_distance(depth)
    return estimate_footprint_clearance_distance(depth, config)


def choose_depth_avoidance_turn(depth: Optional[np.ndarray], fallback: str = "turn_right") -> str:
    depth_m = normalize_depth_to_meters(depth)
    if depth_m is None or depth_m.ndim != 2:
        return fallback

    _, width = depth_m.shape
    if width < 2:
        return fallback

    mid = width // 2
    left = depth_m[:, :mid]
    right = depth_m[:, mid:]

    def side_max(side: np.ndarray) -> Optional[float]:
        valid = side[np.isfinite(side) & (side > 0)]
        if valid.size == 0:
            return None
        return float(np.max(valid))

    left_max = side_max(left)
    right_max = side_max(right)
    if left_max is None and right_max is None:
        return fallback
    if right_max is None:
        return "turn_left"
    if left_max is None:
        return "turn_right"
    return "turn_right" if right_max >= left_max else "turn_left"


def format_depth_debug(
    depth: Optional[np.ndarray],
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
) -> str:
    if depth is None:
        return "depth=None"

    depth_arr = np.asarray(depth)
    if depth_arr.size == 0:
        return f"shape={depth_arr.shape} dtype={depth_arr.dtype} empty=True"

    finite_values = depth_arr[np.isfinite(depth_arr)]
    if finite_values.size == 0:
        return f"shape={depth_arr.shape} dtype={depth_arr.dtype} finite=0"

    positive_values = finite_values[finite_values > 0]
    crop_text = ""
    depth_m = normalize_depth_to_meters(depth_arr)
    if depth_m is not None and depth_m.ndim == 2:
        front_depth, (x0, x1, y0, y1) = get_front_depth_crop(depth_m, config)
        footprint_depth, (fx0, fx1, fy0, fy1) = get_footprint_depth_crop(depth_m, config)
        valid_front = front_depth[np.isfinite(front_depth) & (front_depth > 0)]
        valid_footprint = footprint_depth[np.isfinite(footprint_depth) & (footprint_depth > 0)]
        valid_full = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
        full_text = ""
        if valid_full.size:
            mid = depth_m.shape[1] // 2
            left = depth_m[:, :mid]
            right = depth_m[:, mid:]
            valid_left = left[np.isfinite(left) & (left > 0)]
            valid_right = right[np.isfinite(right) & (right > 0)]
            full_text = f" full_min={float(np.min(valid_full)):.4f}"
            full_text += f" left_max={float(np.max(valid_left)):.4f}" if valid_left.size else " left_max=None"
            full_text += (
                f" right_max={float(np.max(valid_right)):.4f}" if valid_right.size else " right_max=None"
            )
        footprint_text = ""
        if valid_footprint.size:
            footprint_text = (
                f" footprint=(x:{fx0}-{fx1},y:{fy0}-{fy1})"
                f" footprint_min={float(np.min(valid_footprint)):.4f}"
            )
        else:
            footprint_text = f" footprint=(x:{fx0}-{fx1},y:{fy0}-{fy1}) footprint_valid=0"
        if valid_front.size:
            crop_text = (
                f" crop=(x:{x0}-{x1},y:{y0}-{y1})"
                f" crop_min={float(np.min(valid_front)):.4f}"
                f" crop_p10={float(np.percentile(valid_front, config.obstacle_percentile)):.4f}"
                f"{full_text}"
                f"{footprint_text}"
            )
        else:
            crop_text = f" crop=(x:{x0}-{x1},y:{y0}-{y1}) crop_valid=0{full_text}{footprint_text}"

    return (
        f"shape={depth_arr.shape} dtype={depth_arr.dtype} "
        f"finite={finite_values.size}/{depth_arr.size} positive={positive_values.size} "
        f"min={float(np.min(finite_values)):.4f} "
        f"max={float(np.max(finite_values)):.4f}"
        f"{crop_text}"
    )


def has_enough_forward_space(
    depth: Optional[np.ndarray],
    required_distance: Optional[float] = None,
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
    depth_gate_mode: Optional[str] = None,
) -> bool:
    if required_distance is None:
        required_distance = config.required_forward_clearance
    obstacle_distance = estimate_depth_gate_clearance_distance(depth, depth_gate_mode, config)
    if obstacle_distance is None:
        return True
    return obstacle_distance >= required_distance


def next_depth_safe_action(
    action: str,
    depth_provider: Optional[Callable[[], Optional[np.ndarray]]],
    pop_pending_action: Callable[[], Optional[dict]],
    fallback: str = "turn_right",
    config: ObstacleAvoidanceConfig = DEFAULT_OBSTACLE_AVOIDANCE_CONFIG,
    preserve_current_action: Optional[Callable[[str], None]] = None,
    depth_gate_mode: Optional[str] = None,
    blocked_forward_policy: Optional[str] = None,
) -> str:
    depth: Optional[np.ndarray] = None
    depth_loaded = False
    while action == "move_forward":
        if not depth_loaded:
            depth = depth_provider() if depth_provider is not None else None
            depth_loaded = True
        gate_mode = depth_gate_mode or get_depth_gate_mode()
        blocked_policy = blocked_forward_policy or get_blocked_forward_policy()
        obstacle_distance = estimate_depth_gate_clearance_distance(depth, gate_mode, config)
        required_distance = config.required_forward_clearance
        avoidance_turn = choose_depth_avoidance_turn(depth, fallback=fallback)
        print(
            f"[DEBUG][NoMap][Depth] move_forward check: "
            f"gate={gate_mode} clearance_distance={obstacle_distance} required={required_distance} "
            f"blocked_policy={blocked_policy} "
            f"avoidance_turn={avoidance_turn} "
            f"{format_depth_debug(depth, config)}"
        )
        if obstacle_distance is None or obstacle_distance >= required_distance:
            break
        if blocked_policy == BLOCKED_FORWARD_SKIP:
            print(
                f"[DEBUG][NoMap][Depth] skip move_forward: "
                f"gate={gate_mode} clearance_distance={obstacle_distance} required={required_distance}"
            )
            pending_action = pop_pending_action()
            if not pending_action:
                action = fallback
                break
            action = pending_action.get("action", fallback)
            continue
        print(
            f"[DEBUG][NoMap][Depth] avoid move_forward: "
            f"gate={gate_mode} clearance_distance={obstacle_distance} required={required_distance} "
            f"action={avoidance_turn}"
        )
        if preserve_current_action is not None:
            preserve_current_action("move_forward")
        action = avoidance_turn
        break
    return action
