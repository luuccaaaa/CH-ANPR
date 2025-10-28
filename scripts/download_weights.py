#!/usr/bin/env python3
"""Download detector weights from Hugging Face into the local repository."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch YOLOv11 license plate weights from Hugging Face."
    )
    parser.add_argument(
        "--repo-id",
        default="morsetechlab/yolov11-license-plate-detection",
        help="Hugging Face repository to pull from.",
    )
    parser.add_argument(
        "--filename",
        default="license-plate-finetune-v1x.pt",
        help="Weights filename to download.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Git revision (branch, tag, commit) to pin.",
    )
    parser.add_argument(
        "--local-dir",
        default="detector_weights",
        help="Destination directory for the downloaded file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists locally.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "[error] Missing dependency: install huggingface-hub\n"
            "  pip install huggingface-hub",
            file=sys.stderr,
        )
        return 1

    destination_dir = Path(args.local_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    destination_path = destination_dir / Path(args.filename).name
    if destination_path.exists() and not args.force:
        print(f"[skip] File already present: {destination_path}")
        return 0

    print(
        "[info] Downloading "
        f"{args.filename} from {args.repo_id}"
        + (f" @ {args.revision}" if args.revision else "")
    )

    downloaded_path = hf_hub_download(
        repo_id=args.repo_id,
        filename=args.filename,
        revision=args.revision,
        local_dir=destination_dir,
        local_dir_use_symlinks=False,
        force_download=args.force,
    )

    print(f"[done] Saved to: {downloaded_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
