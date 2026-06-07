from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
GU2F_ROOT = ROOT / "gu2f"
if str(GU2F_ROOT) not in sys.path:
    sys.path.insert(0, str(GU2F_ROOT))

from src.revisit_actions import invert_action_chain


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a backwards action chain for NoMap revisit.")
    parser.add_argument("actions", nargs="+", help="Forward actions, e.g. move_forward turn_left move_forward")
    parser.add_argument("--turn-around-action", default="turn_right", choices=["turn_left", "turn_right"])
    parser.add_argument("--turn-around-steps", type=int, default=6)
    args = parser.parse_args()

    print(", ".join(invert_action_chain(args.actions, args.turn_around_action, args.turn_around_steps)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
