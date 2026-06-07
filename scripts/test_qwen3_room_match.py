from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GU2F_ROOT = ROOT / "gu2f"
if str(GU2F_ROOT) not in sys.path:
    sys.path.insert(0, str(GU2F_ROOT))

from src.model_zoo import Qwen3VLM, Qwen3VLMConfig
from src.prompts import build_nomap_room_match_prompt, normalize_nomap_room_match_answer


DEFAULT_IMAGE_A = ROOT / "gu2f/experiments/ep000/images/frame_0037.png"
DEFAULT_IMAGE_B = ROOT / "gu2f/experiments/ep000/images/frame_0027.png"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Use Qwen3-VL-4B to decide whether two frames show the same room."
    )
    parser.add_argument("--image-a", type=Path, default=DEFAULT_IMAGE_A)
    parser.add_argument("--image-b", type=Path, default=DEFAULT_IMAGE_B)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    for image_path in (args.image_a, args.image_b):
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

    model = Qwen3VLM(Qwen3VLMConfig(max_new_tokens=args.max_new_tokens))
    prompt = build_nomap_room_match_prompt()

    result = model.infer([str(args.image_a), str(args.image_b)], prompt)
    raw_answer = result.get("answer", "")
    print(f"Raw answer: {raw_answer}", file=sys.stderr)
    print(normalize_nomap_room_match_answer(raw_answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
