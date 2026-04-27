from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

from .common import read_table, write_json, write_parquet


def c2pa_available() -> bool:
    return importlib.util.find_spec("c2pa") is not None or importlib.util.find_spec("c2pa_python") is not None


def annotate_provenance(manifest: Path, output: Path, summary: Path) -> None:
    df = read_table(manifest).copy()
    available = c2pa_available()
    if "c2pa_present" not in df:
        df["c2pa_present"] = None
    # Keep this offline-only and non-blocking; package model.py must never depend on C2PA.
    df["provenance_extractor"] = "c2pa-python" if available else "unavailable"
    write_parquet(df, output)
    write_json(
        summary,
        {
            "status": "pass",
            "c2pa_available": available,
            "rows": int(len(df)),
            "output": str(output),
            "note": "C2PA extraction is offline-only; submitted model.py must not import c2pa.",
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Annotate manifest with offline provenance extractor status.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("sn34_discriminator/artifacts/manifests/tier0_gasstation_images_manifest_provenance.parquet"))
    parser.add_argument("--summary", type=Path, default=Path("sn34_discriminator/artifacts/reports/tier0_gasstation_images_provenance.json"))
    args = parser.parse_args()
    annotate_provenance(args.manifest, args.output, args.summary)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
