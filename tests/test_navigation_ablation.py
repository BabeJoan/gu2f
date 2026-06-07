import os
import tempfile
import unittest

import numpy as np

from src import policy
from src.nomap_config import clear_nomap_config_cache
from src.seman_nav import (
    build_navigation_semantic_metric_prompt,
    build_target_within_1m_prompt,
    build_waypoint_reached_prompt,
    parse_metric_plan,
    parse_navigation_steps,
    parse_semantic_waypoints,
    parse_target_within_1m,
    parse_waypoint_check,
)


NAV_ANSWER = """
SCENE_ANALYSIS:
- target ahead

STEP 1:
WAYPOINT_ID: W1
WAYPOINT: face to open floor near sofa
REACHED_IF: open floor near sofa is centered or directly in front of me

ACTIONS:
- TURN_RIGHT 30

STEP 2:
WAYPOINT_ID: W2
WAYPOINT: open floor near sofa right in front of me
REACHED_IF: open floor near sofa is right in front of me and traversable

ACTIONS:
- MOVE_FORWARD 0.25

STEP 3:
WAYPOINT_ID: W3
WAYPOINT: target object
REACHED_IF: target object is within about 1 meter

ACTIONS:
- MOVE_FORWARD 0.25
"""


REPLAN_NAV_ANSWER = """
SCENE_ANALYSIS:
- corrected target path

STEP 1:
WAYPOINT_ID: W1
WAYPOINT: corrected open floor
REACHED_IF: corrected open floor is centered

ACTIONS:
- TURN_LEFT 30
"""


class FakeNavModel:
    def __init__(
        self,
        check_answers=None,
        close_answer="TARGET_DISTANCE_M: 2.0\nREASONING: target depth region is far",
        visibility_answers=None,
    ):
        self.check_answers = list(check_answers or [])
        self.close_answer = close_answer
        self.visibility_answers = list(visibility_answers or [])
        self.nav_calls = 0
        self.check_calls = 0
        self.close_calls = 0
        self.visibility_calls = 0

    def infer(self, image, prompt):
        prompt_lower = prompt.lower()
        if "scene understanding module" in prompt_lower:
            return {
                "answer": (
                    '{"room_type":"living_room","visible_objects":["sofa"],'
                    '"view_scope":"room","doors":[],"description":"living room"}'
                )
            }
        if "estimating the target distance" in prompt_lower:
            self.close_calls += 1
            return {"answer": self.close_answer}
        if "is the" in prompt_lower and "visible" in prompt_lower:
            self.visibility_calls += 1
            if self.visibility_answers:
                return {"answer": self.visibility_answers.pop(0)}
            return {"answer": "yes"}
        if "checking a closed-loop semantic navigation waypoint" in prompt_lower:
            self.check_calls += 1
            if self.check_answers:
                return {"answer": self.check_answers.pop(0)}
            return {"answer": "REACHED: yes\nCONTINUE_OLD_PLAN: yes\nREASONING: reached"}
        if "expert robot navigation system" in prompt_lower:
            self.nav_calls += 1
            return {"answer": NAV_ANSWER if self.nav_calls == 1 else REPLAN_NAV_ANSWER}
        if "navigation module" in prompt_lower:
            return {"answer": "ACTION_SEQUENCE: stop"}
        return {"answer": "yes"}


def depth():
    return np.full((8, 8), 5.0, dtype=np.float32)


class NavigationAblationTests(unittest.TestCase):
    def setUp(self):
        policy.NOMAP_SESSION_STATE.clear()
        policy.NOMAP_ACTION_SEQUENCES.clear()
        policy.NOMAP_RAW_ACTION_HISTORY.clear()
        policy.ACTION_HISTORY.clear()
        os.environ.pop("NOMAP_NAV_ABLATION", None)
        os.environ.pop("NOMAP_CONFIG_FILE", None)
        clear_nomap_config_cache()

    def tearDown(self):
        os.environ.pop("NOMAP_NAV_ABLATION", None)
        os.environ.pop("NOMAP_CONFIG_FILE", None)
        clear_nomap_config_cache()

    def test_parse_step_waypoints_metric_plan_and_check(self):
        nav_prompt = build_navigation_semantic_metric_prompt("chair")
        self.assertIn("Image-left means the agent's left", nav_prompt)
        self.assertIn("target on image-left -> TURN_LEFT", nav_prompt)
        self.assertIn("target on image-right -> TURN_RIGHT", nav_prompt)
        self.assertIn("Do not make a doorway or another room the first waypoint", nav_prompt)
        self.assertNotIn("WAYPOINT: face to doorway", nav_prompt)

        waypoints = parse_semantic_waypoints(NAV_ANSWER)
        metric_plan = parse_metric_plan(NAV_ANSWER)
        stages = parse_navigation_steps(NAV_ANSWER)

        self.assertEqual(waypoints, ["face to open floor near sofa", "open floor near sofa right in front of me", "target object"])
        self.assertEqual(metric_plan, [("TURN_RIGHT", 30.0), ("MOVE_FORWARD", 0.25), ("MOVE_FORWARD", 0.25)])
        self.assertEqual(stages[0].waypoint, "face to open floor near sofa")
        self.assertEqual(stages[0].reached_if, "open floor near sofa is centered or directly in front of me")
        self.assertEqual(stages[0].actions, ["turn_right"])
        self.assertEqual(stages[1].actions, ["move_forward"])
        self.assertEqual(stages[2].actions, ["move_forward"])

        mixed = """
        STEP 1:
        WAYPOINT: doorway
        REACHED_IF: doorway is centered and traversable
        ACTIONS:
        - TURN_LEFT 30
        - MOVE_FORWARD 0.25
        """
        mixed_stages = parse_navigation_steps(mixed)
        self.assertEqual([stage.actions for stage in mixed_stages], [["turn_left"], ["move_forward"]])

        close_prompt = build_target_within_1m_prompt("chair")
        self.assertIn("TARGET_DISTANCE_M", close_prompt)
        self.assertIn("Do not decide whether to stop", close_prompt)
        self.assertEqual(parse_target_within_1m("TARGET_DISTANCE_M: 0.82\nREASONING: close"), 0.82)
        self.assertIsNone(parse_target_within_1m("TARGET_DISTANCE_M: unknown\nREASONING: unclear"))

        prompt = build_waypoint_reached_prompt("chair", "open floor", "open floor centered", replan_check=True)
        self.assertIn("open floor centered", prompt)
        self.assertIn("CONTINUE_OLD_PLAN", prompt)
        parsed = parse_waypoint_check("REACHED: no\nCONTINUE_OLD_PLAN: no\nREPLAN_REASON: drifted")
        self.assertEqual(parsed["reached"], "no")
        self.assertEqual(parsed["continue_old_plan"], "no")
        self.assertEqual(parsed["replan_reason"], "drifted")

    def test_baseline_keeps_existing_full_queue_behavior(self):
        os.environ["NOMAP_NAV_ABLATION"] = "baseline"
        model = FakeNavModel()
        action, *_ = policy.nomap_policy("baseline", "chair", np.zeros((8, 8, 3)), model, depth_provider=depth)

        self.assertEqual(action, "turn_right")
        self.assertEqual(model.close_calls, 1)
        self.assertEqual(model.nav_calls, 1)
        self.assertEqual(
            [item["action"] for item in policy.get_nomap_action_sequence("baseline")],
            ["move_forward", "move_forward", "stop"],
        )

    def test_navigation_stops_when_target_already_within_1m(self):
        model = FakeNavModel(close_answer="TARGET_DISTANCE_M: 0.82\nREASONING: average target depth")
        action, stage, *_ = policy.nomap_policy("close", "chair", np.zeros((8, 8, 3)), model, depth_provider=depth)

        self.assertEqual(action, "stop")
        self.assertEqual(stage, "nomap_navigation_done")
        self.assertEqual(model.close_calls, 1)
        self.assertEqual(model.nav_calls, 0)

    def test_waypoint_check_advances_after_stage_check(self):
        os.environ["NOMAP_NAV_ABLATION"] = "waypoint_check"
        model = FakeNavModel(check_answers=["REACHED: yes\nREASONING: at first waypoint"])
        rgb = np.zeros((8, 8, 3))

        first = policy.nomap_policy("wp", "chair", rgb, model, depth_provider=depth)[0]
        second = policy.nomap_policy("wp", "chair", rgb, model, depth_provider=depth)[0]
        third = policy.nomap_policy("wp", "chair", rgb, model, depth_provider=depth)[0]

        self.assertEqual([first, second, third], ["turn_right", "move_forward", "move_forward"])
        self.assertEqual(model.check_calls, 2)
        self.assertEqual(policy.NOMAP_SESSION_STATE["wp"]["semantic_nav"]["stage_idx"], 2)

    def test_waypoint_check_replans_when_stage_check_fails(self):
        os.environ["NOMAP_NAV_ABLATION"] = "waypoint_check"
        model = FakeNavModel(check_answers=["REACHED: no\nREASONING: not there"])
        rgb = np.zeros((8, 8, 3))

        policy.nomap_policy("replan", "chair", rgb, model, depth_provider=depth)
        action = policy.nomap_policy("replan", "chair", rgb, model, depth_provider=depth)[0]

        self.assertEqual(action, "turn_left")
        self.assertEqual(model.nav_calls, 2)
        self.assertEqual(policy.NOMAP_SESSION_STATE["replan"]["semantic_nav"]["replans"], 1)

    def test_step_check_can_advance_before_stage_plan_is_exhausted(self):
        os.environ["NOMAP_NAV_ABLATION"] = "step_check"
        model = FakeNavModel(check_answers=["REACHED: yes\nREASONING: already at first waypoint"])
        rgb = np.zeros((8, 8, 3))

        first = policy.nomap_policy("step", "chair", rgb, model, depth_provider=depth)[0]
        second = policy.nomap_policy("step", "chair", rgb, model, depth_provider=depth)[0]

        self.assertEqual(first, "turn_right")
        self.assertEqual(second, "move_forward")
        self.assertEqual(model.check_calls, 1)
        self.assertEqual(policy.NOMAP_SESSION_STATE["step"]["semantic_nav"]["stage_idx"], 1)

    def test_nav_ablation_can_come_from_config_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            handle.write('{"navigation": {"nav_ablation": "step_check"}}')
            config_path = handle.name
        try:
            os.environ["NOMAP_CONFIG_FILE"] = config_path
            clear_nomap_config_cache()
            model = FakeNavModel(check_answers=["REACHED: yes\nREASONING: already at first waypoint"])
            rgb = np.zeros((8, 8, 3))

            first = policy.nomap_policy("config_step", "chair", rgb, model, depth_provider=depth)[0]
            second = policy.nomap_policy("config_step", "chair", rgb, model, depth_provider=depth)[0]

            self.assertEqual([first, second], ["turn_right", "move_forward"])
            self.assertEqual(policy.NOMAP_SESSION_STATE["config_step"]["semantic_nav"]["mode"], "step_check")
        finally:
            os.unlink(config_path)

    def test_step_check_no_replan_never_replans_on_failed_check(self):
        os.environ["NOMAP_NAV_ABLATION"] = "step_check_no_replan"
        model = FakeNavModel(
            check_answers=[
                "REACHED: no\nCONTINUE_OLD_PLAN: no\nREASONING: not aligned yet",
                "REACHED: no\nCONTINUE_OLD_PLAN: no\nREASONING: still not there",
            ]
        )
        rgb = np.zeros((8, 8, 3))

        first = policy.nomap_policy("no_replan", "chair", rgb, model, depth_provider=depth)[0]
        second = policy.nomap_policy("no_replan", "chair", rgb, model, depth_provider=depth)[0]

        self.assertEqual([first, second], ["turn_right", "move_forward"])
        self.assertEqual(model.nav_calls, 1)
        self.assertEqual(policy.NOMAP_SESSION_STATE["no_replan"]["semantic_nav"]["replans"], 0)

    def test_replan_check_replans_when_old_plan_invalid(self):
        os.environ["NOMAP_NAV_ABLATION"] = "replan_check"
        model = FakeNavModel(check_answers=["REACHED: no\nCONTINUE_OLD_PLAN: no\nREPLAN_REASON: pose changed"])
        rgb = np.zeros((8, 8, 3))

        policy.nomap_policy("rpc", "chair", rgb, model, depth_provider=depth)
        action = policy.nomap_policy("rpc", "chair", rgb, model, depth_provider=depth)[0]

        self.assertEqual(action, "turn_left")
        self.assertEqual(model.nav_calls, 2)
        self.assertEqual(policy.NOMAP_SESSION_STATE["rpc"]["semantic_nav"]["replans"], 1)

    def test_replan_reacquires_target_before_new_plan_when_target_not_visible(self):
        os.environ["NOMAP_NAV_ABLATION"] = "waypoint_check"
        model = FakeNavModel(
            check_answers=["REACHED: no\nREASONING: not there"],
            visibility_answers=["yes", "no", "yes"],
        )
        rgb = np.zeros((8, 8, 3))

        policy.nomap_policy("reacquire", "chair", rgb, model, depth_provider=depth)
        scan_action = policy.nomap_policy("reacquire", "chair", rgb, model, depth_provider=depth)[0]
        replan_action = policy.nomap_policy("reacquire", "chair", rgb, model, depth_provider=depth)[0]

        self.assertEqual(scan_action, "turn_left")
        self.assertEqual(replan_action, "turn_left")
        self.assertEqual(model.nav_calls, 2)
        self.assertGreaterEqual(model.visibility_calls, 3)


if __name__ == "__main__":
    unittest.main()
