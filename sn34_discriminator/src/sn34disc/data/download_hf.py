from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .common import write_json


def inspect_dataset(repo_id: str) -> dict[str, object]:
    api = HfApi()
    info = api.dataset_info(repo_id=repo_id)
    siblings = getattr(info, "siblings", []) or []
    return {
        "repo_id": repo_id,
        "sha": getattr(info, "sha", None),
        "private": getattr(info, "private", None),
        "gated": getattr(info, "gated", None),
        "card_data": getattr(info, "card_data", None),
        "file_count": len(siblings),
        "files_preview": [s.rfilename for s in siblings[:20]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect or snapshot a Hugging Face dataset.")
    parser.add_argument("repo_id")
    parser.add_argument("--snapshot", action="store_true")
    parser.add_argument("--local-dir", type=Path, default=None)
    parser.add_argument("--allow-patterns", nargs="*", default=None)
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/hf_dataset_inspect.json"))
    args = parser.parse_args()
    report = inspect_dataset(args.repo_id)
    if args.snapshot:
        if args.local_dir is None:
            raise ValueError("--local-dir is required with --snapshot")
        path = snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(args.local_dir),
            allow_patterns=args.allow_patterns,
        )
        report["snapshot_path"] = path
    write_json(args.report, report)
    print(f"wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
