import os
import tempfile
import unittest

import numpy as np

from src.nomap_config import clear_nomap_config_cache
from src.obstacle_avoidance import (
    BLOCKED_FORWARD_SKIP,
    BLOCKED_FORWARD_TURN_RETRY,
    choose_depth_avoidance_turn,
    DEPTH_GATE_FOOTPRINT,
    DEPTH_GATE_FULL_IMAGE,
    estimate_full_image_clearance_distance,
    estimate_footprint_clearance_distance,
    get_blocked_forward_policy,
    get_depth_gate_mode,
    has_enough_forward_space,
    next_depth_safe_action,
)


class ObstacleAvoidanceTests(unittest.TestCase):
    def setUp(self):
        os.environ.pop("NOMAP_DEPTH_GATE", None)
        os.environ.pop("NOMAP_BLOCKED_FORWARD", None)
        os.environ.pop("NOMAP_CONFIG_FILE", None)
        clear_nomap_config_cache()

    def tearDown(self):
        os.environ.pop("NOMAP_DEPTH_GATE", None)
        os.environ.pop("NOMAP_BLOCKED_FORWARD", None)
        os.environ.pop("NOMAP_CONFIG_FILE", None)
        clear_nomap_config_cache()

    def test_full_image_min_blocks_forward_and_turns_to_deeper_side(self):
        depth = np.full((4, 6), 1.0, dtype=np.float32)
        depth[:, :3] = 0.5
        depth[0, 0] = 0.1718
        depth[:, 3:] = 4.3211

        self.assertAlmostEqual(estimate_full_image_clearance_distance(depth), 0.1718, places=4)
        self.assertFalse(
            has_enough_forward_space(
                depth,
                required_distance=0.25,
                depth_gate_mode=DEPTH_GATE_FULL_IMAGE,
            )
        )
        self.assertEqual(choose_depth_avoidance_turn(depth), "turn_right")

    def test_unsafe_forward_is_preserved_for_retry(self):
        os.environ["NOMAP_DEPTH_GATE"] = DEPTH_GATE_FULL_IMAGE
        os.environ["NOMAP_BLOCKED_FORWARD"] = BLOCKED_FORWARD_TURN_RETRY
        depth = np.full((4, 6), 1.0, dtype=np.float32)
        depth[0, 0] = 0.1718
        depth[:, 3:] = 4.3211
        preserved = []

        action = next_depth_safe_action(
            "move_forward",
            depth_provider=lambda: depth,
            pop_pending_action=lambda: None,
            fallback="turn_left",
            preserve_current_action=preserved.append,
        )

        self.assertEqual(action, "turn_right")
        self.assertEqual(preserved, ["move_forward"])

    def test_skip_policy_drops_blocked_forward_and_uses_next_action(self):
        depth = np.full((4, 6), 1.0, dtype=np.float32)
        depth[0, 0] = 0.1718
        pending = [{"action": "turn_left"}]
        preserved = []

        action = next_depth_safe_action(
            "move_forward",
            depth_provider=lambda: depth,
            pop_pending_action=lambda: pending.pop(0) if pending else None,
            fallback="turn_right",
            preserve_current_action=preserved.append,
            depth_gate_mode=DEPTH_GATE_FULL_IMAGE,
            blocked_forward_policy=BLOCKED_FORWARD_SKIP,
        )

        self.assertEqual(action, "turn_left")
        self.assertEqual(pending, [])
        self.assertEqual(preserved, [])

    def test_footprint_gate_ignores_upper_corner_but_blocks_lower_corridor(self):
        depth = np.full((8, 10), 1.0, dtype=np.float32)
        depth[0, 0] = 0.1

        self.assertGreaterEqual(estimate_footprint_clearance_distance(depth), 0.25)
        self.assertTrue(
            has_enough_forward_space(
                depth,
                required_distance=0.25,
                depth_gate_mode=DEPTH_GATE_FOOTPRINT,
            )
        )

        depth[6, 5] = 0.1
        self.assertLess(estimate_footprint_clearance_distance(depth), 0.25)
        self.assertFalse(
            has_enough_forward_space(
                depth,
                required_distance=0.25,
                depth_gate_mode=DEPTH_GATE_FOOTPRINT,
            )
        )

    def test_depth_gate_can_come_from_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write(
                '{"obstacle_avoidance": {"depth_gate": "full_image", "blocked_forward": "skip"}}'
            )
            config_path = handle.name
        try:
            os.environ["NOMAP_CONFIG_FILE"] = config_path
            clear_nomap_config_cache()
            self.assertEqual(get_depth_gate_mode(), DEPTH_GATE_FULL_IMAGE)
            self.assertEqual(get_blocked_forward_policy(), BLOCKED_FORWARD_SKIP)
        finally:
            os.unlink(config_path)


if __name__ == "__main__":
    unittest.main()
