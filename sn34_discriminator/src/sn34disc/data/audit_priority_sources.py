from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi

from .common import write_json, write_parquet


PRIORITY_DATASETS = [
    ("tier0", "gasstation/gs-images-v3", "synthetic", "fresh GAS-Station image stream"),
    ("tier1_real", "nlphuji/flickr30k", "real", "fixed retention/calibration real-image slice"),
    ("tier1_real", "drawthingsai/megalith-10m", "real", "broad real-image source"),
    ("tier1_real", "bitmind/bm-eidon-image", "real", "BitMind real image source"),
    ("tier1_synthetic", "bitmind/Dalle-3-1M", "synthetic", "DALL-E synthetic source"),
    ("tier1_synthetic", "bitmind/JourneyDB", "synthetic", "Midjourney/JourneyDB synthetic source"),
    ("tier1_synthetic", "bitmind/GenImage_MidJourney", "synthetic", "MidJourney synthetic source"),
    ("tier1_synthetic", "bitmind/klingai-images", "synthetic", "Kling image source"),
    ("tier1_synthetic", "bitmind/ideogram-27k", "synthetic", "Ideogram source"),
    ("tier1_semisynthetic", "bitmind/face-swap", "semisynthetic", "face-swap hard cases"),
    ("tier1_hard", "bitmind/FakeClue", "synthetic", "artifact-annotated hard cases"),
    ("tier1_hard", "Rapidata/bananamark-dataset", "synthetic", "hard benchmark-style cases"),
    ("tier2_eval", "deepfakesMSU/NTIRE-RobustAIGenDetection-val", "synthetic", "NTIRE robust AIGC validation if licensed"),
]


def _card_value(card_data: Any, key: str) -> Any:
    if card_data is None:
        return None
    if isinstance(card_data, dict):
        return card_data.get(key)
    return getattr(card_data, key, None)


def _jsonable(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return json.dumps(value, sort_keys=True, default=str)


def audit_sources() -> pd.DataFrame:
    api = HfApi()
    rows: list[dict[str, Any]] = []
    accessed_at = datetime.now(timezone.utc).isoformat()
    for tier, repo_id, target_media_type, role in PRIORITY_DATASETS:
        row: dict[str, Any] = {
            "tier": tier,
            "repo_id": repo_id,
            "target_media_type": target_media_type,
            "role": role,
            "accessed_at": accessed_at,
            "status": "unknown",
            "sha": None,
            "private": None,
            "gated": None,
            "license": None,
            "tags": None,
            "file_count": None,
            "first_files": None,
            "error": None,
        }
        try:
            info = api.dataset_info(repo_id=repo_id)
            siblings = getattr(info, "siblings", []) or []
            card_data = getattr(info, "card_data", None)
            row.update(
                {
                    "status": "available",
                    "sha": getattr(info, "sha", None),
                    "private": getattr(info, "private", None),
                    "gated": getattr(info, "gated", None),
                    "license": _jsonable(_card_value(card_data, "license")),
                    "tags": _jsonable(getattr(info, "tags", None)),
                    "file_count": len(siblings),
                    "first_files": _jsonable([s.rfilename for s in siblings[:20]]),
                }
            )
        except Exception as exc:
            row["status"] = "error"
            row["error"] = repr(exc)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit first-wave HF datasets without downloading snapshots.")
    parser.add_argument("--parquet", type=Path, default=Path("sn34_discriminator/artifacts/manifests/priority_hf_source_audit.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/priority_hf_source_audit.json"))
    args = parser.parse_args()
    df = audit_sources()
    write_parquet(df, args.parquet)
    summary = {
        "status": "pass",
        "rows": int(len(df)),
        "available": int((df["status"] == "available").sum()),
        "errors": int((df["status"] == "error").sum()),
        "gated_true": int((df["gated"] == True).sum()),
        "parquet": str(args.parquet),
        "by_status": df.groupby("status").size().to_dict(),
        "error_repos": df.loc[df["status"] == "error", ["repo_id", "error"]].to_dict("records"),
    }
    write_json(args.summary, summary)
    print(f"wrote {args.parquet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
