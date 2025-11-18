from __future__ import annotations
import argparse
import os
import sys
from typing import Dict, Optional

from huggingface_hub import snapshot_download


_REPO_REGISTERY = {
    "omnispatial": "qizekun/OmniSpatial",
    "vsi": "nyu-visionx/VSI-Bench",
    "spatialeval": "microsoft/VISION_LANGUAGE"
}



def download_benchmark(benchmark: str, repo_id: str, base_dir: str="data/benchmarks") -> str:
    """
    downloads a dataset snapshot from HF into data/benchmarks/{benchmark}
    """

    local_dir = os.path.join(base_dir, benchmark)
    os.makedirs(local_dir, exist_ok=True)

    print(f"[INFO] Downloading '{benchmark}' from '{repo_id}' to {local_dir}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=local_dir,
        local_dir_use_symlinks=False,
    )
    print(f"[OK] {benchmark} dataset downloaded to {local_dir}")
    return local_dir


def main():
    parser = argparse.ArgumentParser(
        description="Download one or more spatial reasoning benchmarks from Hugging Face."
    )
    parser.add_argument(
        "--benchmark",
        "-b",
        action="append",
        help="Benchmark key (repeatable). Known keys: "
             + ", ".join(_REPO_REGISTERY.keys())
             + ". If omitted with --all, downloads all known (with repo available).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all benchmarks that have a known repo mapping.",
    )
    parser.add_argument(
        "--repo-id",
        help="Explicit HF repo id (e.g., 'qizekun/OmniSpatial'). "
             "Use when the benchmark has no default mapping.",
    )
    parser.add_argument(
        "--base-dir",
        default="data/benchmarks",
        help="Base directory for downloads (default: data/benchmarks).",
    )

    args = parser.parse_args()

    if args.all and args.benchmark:
        print("[WARN] Both --all and --benchmark provided; using the explicit --benchmark list.")
    if args.benchmark:
        benchmarks = args.benchmark
    elif args.all:
        benchmarks = list(_REPO_REGISTERY.keys())
    else:
        print("[ERROR] Provide --benchmark (one or more) or --all.")
        sys.exit(1)

    any_success = False
    for b in benchmarks:
        b_norm = b.strip().lower()
        if b_norm not in _REPO_REGISTERY:
            print(f"[ERROR] Unknown benchmark '{b}'. Known: {', '.join(_REPO_REGISTERY.keys())}")
            continue

        repo_id = _REPO_REGISTERY[b_norm]
        if repo_id is None:
            if not args.repo_id:
                print(f"[ERROR] No default repo for '{b_norm}'. Supply --repo-id to proceed.")
                continue
            repo_id = args.repo_id

        try:
            download_benchmark(b_norm, repo_id, base_dir=args.base_dir)
            any_success = True
        except Exception as e:
            print(f"[ERROR] Failed to download '{b_norm}': {e}")

    if not any_success:
        sys.exit(2)




if __name__ == "__main__":
    main()
