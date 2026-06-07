import os
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GU2F_ROOT = ROOT / "gu2f"
if str(GU2F_ROOT) not in sys.path:
    sys.path.insert(0, str(GU2F_ROOT))

from src.model_zoo import load_model
from src.prompts import build_nomap_scene_understanding_prompt, extract_nomap_json

FRAME9 = ROOT / "gu2f" / "experiments" / "ep009" / "images" / "frame_0009.png"


@unittest.skipUnless(
    os.environ.get("NOMAP_RUN_VLM_PROMPT_TESTS") == "1",
    "set NOMAP_RUN_VLM_PROMPT_TESTS=1 to run VLM prompt integration tests",
)
class SceneUnderstandingPromptIntegrationTests(unittest.TestCase):
    def test_frame9_outputs_two_visible_frontiers(self):
        self.assertTrue(FRAME9.exists(), f"missing test image: {FRAME9}")

        model_name = os.environ.get("NOMAP_SCENE_TEST_MODEL", "qwen3_vl_4b")
        model = load_model(model_name)
        prompt = build_nomap_scene_understanding_prompt("target")

        result = model.infer(str(FRAME9), prompt)
        raw_answer = result.get("answer", "")
        parsed = extract_nomap_json(raw_answer)
        self.assertIsNotNone(parsed, f"failed to parse JSON from answer:\n{raw_answer}")

        frontiers = parsed.get("frontiers")
        self.assertIsInstance(frontiers, list, f"frontiers missing or not a list:\n{raw_answer}")
        self.assertGreaterEqual(
            len(frontiers),
            2,
            "frame9 should expose two visually distinct openings/frontiers "
            f"(left closet opening and right doorway/hallway). Raw answer:\n{raw_answer}",
        )

        locations = {int(item.get("qualitative_location", 99)) for item in frontiers if isinstance(item, dict)}
        self.assertIn(-1, locations, f"expected a left-side frontier. Raw answer:\n{raw_answer}")
        self.assertIn(1, locations, f"expected a right-side frontier. Raw answer:\n{raw_answer}")

        descriptions = " ".join(
            str(item.get("description", "")).lower()
            + " "
            + " ".join(str(obj).lower() for obj in item.get("visible_beyond_objects", []))
            for item in frontiers
            if isinstance(item, dict)
        )
        self.assertRegex(
            descriptions,
            r"clothes|hangers|closet",
            f"expected left frontier evidence for closet/clothes. Raw answer:\n{raw_answer}",
        )
        self.assertRegex(
            descriptions,
            r"hallway|mirror|wall art|adjacent",
            f"expected right frontier evidence for hallway/adjacent space. Raw answer:\n{raw_answer}",
        )


if __name__ == "__main__":
    unittest.main()
