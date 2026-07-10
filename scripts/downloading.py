#!/usr/bin/env python3
"""Download NVIDIA LocateAnything-3B from Hugging Face.

The model is saved under /hrmiao/locate_anything_model by default.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


DEFAULT_REPO_ID = "nvidia/LocateAnything-3B"
DEFAULT_OUTPUT_DIR = Path("/hrmiao/locate_anything_model")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download LocateAnything-3B from Hugging Face to a local directory."
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face repo id. Default: {DEFAULT_REPO_ID}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to store the model. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        help="Hugging Face token. Defaults to HF_TOKEN or HUGGING_FACE_HUB_TOKEN env var.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional model revision, branch, or commit hash.",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT"),
        help="Optional Hugging Face endpoint, e.g. https://hf-mirror.com.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Parallel download workers. Use 1 for unstable networks. Default: 1.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Retry count for transient network failures. Default: 5.",
    )
    parser.add_argument(
        "--retry-sleep",
        type=int,
        default=20,
        help="Seconds to wait between retries. Default: 20.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "Missing dependency: huggingface_hub\n"
            "Install it with:\n"
            "  pip install -U huggingface_hub",
            file=sys.stderr,
        )
        return 1

    print(f"Downloading {args.repo_id} to {output_dir}")
    if args.endpoint:
        print(f"Using endpoint: {args.endpoint}")
    print("This model is large; the first download may take a while.")

    last_error: Exception | None = None
    for attempt in range(1, args.retries + 1):
        try:
            local_path = snapshot_download(
                repo_id=args.repo_id,
                repo_type="model",
                revision=args.revision,
                token=args.token,
                local_dir=str(output_dir),
                max_workers=max(1, args.max_workers),
            )
            print(f"Download complete: {local_path}")
            return 0
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"Attempt {attempt}/{args.retries} failed: {exc}", file=sys.stderr)
            if attempt < args.retries:
                print(f"Retrying in {args.retry_sleep} seconds...", file=sys.stderr)
                time.sleep(args.retry_sleep)

    print(f"Download failed: {last_error}", file=sys.stderr)
    print(
        "\nThis is usually a network or Hugging Face access issue.\n"
        "Try the mirror endpoint:\n"
        "  python scripts/downloading.py --endpoint https://hf-mirror.com\n\n"
        "If the repo requires agreement or authentication, visit:\n"
        f"  https://huggingface.co/{args.repo_id}\n"
        "then set your token:\n"
        "  export HF_TOKEN=hf_xxx",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
