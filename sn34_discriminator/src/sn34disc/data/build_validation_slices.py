from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .common import manifest_hash, read_table, write_json, write_parquet
from .dedupe_images import detect_split_leakage
from .manifest_policy import DEFAULT_B2_VALIDATION_SLICE_DIR, DEFAULT_C2_SPLIT_MANIFEST


def _false_mask(df: pd.DataFrame) -> pd.Series:
    return pd.Series(False, index=df.index)


def _base_val(df: pd.DataFrame) -> pd.Series:
    return df["split"].astype(str).eq("val") if "split" in df.columns else _false_mask(df)


def _gas_weeks(df: pd.DataFrame) -> list[str]:
    if "gasstation_week" not in df.columns:
        return []
    values = df["gasstation_week"].dropna().astype(str)
    values = values[values.ne("") & values.ne("None") & values.ne("nan")]
    return sorted(values.unique().tolist())


def _gas_recent(df: pd.DataFrame) -> pd.Series:
    weeks = _gas_weeks(df)
    if not weeks:
        return _false_mask(df)
    return df["gasstation_week"].astype(str).eq(weeks[-1])


def _gas_old(df: pd.DataFrame) -> pd.Series:
    weeks = _gas_weeks(df)
    if len(weeks) < 2:
        return _false_mask(df)
    return df["gasstation_week"].astype(str).isin(weeks[:-1])


def _contains_any(series: pd.Series, keywords: tuple[str, ...]) -> pd.Series:
    values = series.fillna("").astype(str).str.lower()
    return values.map(lambda value: any(keyword in value for keyword in keywords))


def _faces(df: pd.DataFrame) -> pd.Series:
    keywords = ("face", "ffhq", "celeb", "fddb", "lfw", "portrait", "faceswap", "disguise", "soloface")
    mask = _false_mask(df)
    for column in ["dataset", "generator_family", "generator_model"]:
        if column in df.columns:
            mask = mask | _contains_any(df[column], keywords)
    return mask


def _documents(df: pd.DataFrame) -> pd.Series:
    keywords = ("doc", "ocr", "receipt", "invoice", "form", "mugshot", "smartdoc")
    mask = _false_mask(df)
    for column in ["dataset", "vertical", "generator_family", "generator_model"]:
        if column in df.columns:
            mask = mask | _contains_any(df[column], keywords)
    return mask


def _low_quality(df: pd.DataFrame, max_pixels: int = 256 * 256) -> pd.Series:
    if "pixel_count" in df.columns:
        pixels = df["pixel_count"].fillna(0).astype("int64")
    elif "width" in df.columns and "height" in df.columns:
        pixels = df["width"].fillna(0).astype("int64") * df["height"].fillna(0).astype("int64")
    else:
        return _false_mask(df)
    return pixels.between(1, max_pixels)


def _dataset_match(df: pd.DataFrame, substring: str) -> pd.Series:
    col = df["dataset"].fillna("").astype(str).str.lower() if "dataset" in df.columns else pd.Series("", index=df.index)
    return col.str.contains(substring.lower(), regex=False)


def _domain_match(df: pd.DataFrame, domain: str) -> pd.Series:
    if "domain" in df.columns:
        return df["domain"].fillna("").astype(str).str.lower().eq(domain.lower())
    return _false_mask(df)


def _gas_specific_week(df: pd.DataFrame, week: str) -> pd.Series:
    if "gasstation_week" not in df.columns:
        return _false_mask(df)
    return df["gasstation_week"].fillna("").astype(str).eq(week)


def _slice_defs() -> dict[str, Callable[[pd.DataFrame], pd.Series]]:
    return {
        # ── Original slices ───────────────────────────────────────────────────
        "val_static": lambda df: _base_val(df),
        "val_gas_recent": lambda df: _base_val(df) & _gas_recent(df),
        "val_gas_old": lambda df: _base_val(df) & _gas_old(df),
        "val_semisynthetic": lambda df: _base_val(df) & df["media_type"].astype(str).eq("semisynthetic"),
        "val_distorted": lambda df: _base_val(df),
        "val_faces": lambda df: _base_val(df) & _faces(df),
        "val_documents": lambda df: _base_val(df) & _documents(df),
        "val_low_quality": lambda df: _base_val(df) & _low_quality(df),
        # ── B.2.9 domain slices (added for recovery from E.2 failures) ────────
        "val_nano_banana": lambda df: _base_val(df) & _dataset_match(df, "nano-banana"),
        "val_genimage_mj": lambda df: _base_val(df) & _dataset_match(df, "genimage-midjourney"),
        "val_fakeclue_doc": lambda df: _base_val(df) & _dataset_match(df, "fakeclue-fake-doc"),
        "val_fakeclue_ffpp": lambda df: _base_val(df) & _dataset_match(df, "fakeclue-fake-ffpp"),
        "val_gas_w18": lambda df: _base_val(df) & _gas_specific_week(df, "2026W18"),
        "val_celeb_a_hq": lambda df: _base_val(df) & _dataset_match(df, "celeb-a-hq"),
        "val_openfake": lambda df: _base_val(df) & _dataset_match(df, "openfake"),
        "val_idnet": lambda df: _base_val(df) & _dataset_match(df, "idnet"),
        "val_domain_general": lambda df: _base_val(df) & _domain_match(df, "general"),
        "val_domain_faces": lambda df: _base_val(df) & _domain_match(df, "faces"),
        "val_domain_documents": lambda df: _base_val(df) & _domain_match(df, "documents"),
    }


def _count_dict(df: pd.DataFrame, column: str, limit: int = 50) -> dict[str, int]:
    if column not in df.columns or df.empty:
        return {}
    counts = df[column].fillna("unknown").astype(str).value_counts().head(limit)
    return {str(key): int(value) for key, value in counts.to_dict().items()}


def _leakage_against_training(full_df: pd.DataFrame, slice_df: pd.DataFrame, slice_name: str) -> list[dict[str, object]]:
    reports = []
    for split in ["train", "calibration"]:
        if "split" not in full_df.columns:
            continue
        other = full_df[full_df["split"].astype(str).eq(split)]
        reports.append(detect_split_leakage(slice_df, other, slice_name, split))
    return reports


def build_validation_slices(
    split_manifest: Path,
    output_dir: Path,
    report_path: Path,
    min_slice_rows: int = 20,
) -> dict[str, Any]:
    df = read_table(split_manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: dict[str, Any] = {}
    for name, mask_fn in _slice_defs().items():
        slice_df = df[mask_fn(df)].copy().reset_index(drop=True)
        if len(slice_df) < min_slice_rows:
            reports[name] = {
                "status": "skip",
                "rows": int(len(slice_df)),
                "reason": f"fewer than min_slice_rows={min_slice_rows}",
            }
            continue
        output = output_dir / f"{name}.parquet"
        write_parquet(slice_df, output)
        leakage = _leakage_against_training(df, slice_df, name)
        leakage_status = "pass" if all(item["status"] == "pass" for item in leakage) else "fail"
        reports[name] = {
            "status": leakage_status,
            "rows": int(len(slice_df)),
            "output": str(output),
            "output_sha256": manifest_hash(output),
            "leakage_against_train_and_calibration": leakage,
            "by_label": _count_dict(slice_df, "label"),
            "by_media_type": _count_dict(slice_df, "media_type"),
            "by_dataset_top": _count_dict(slice_df, "dataset"),
            "by_generator_family_top": _count_dict(slice_df, "generator_family"),
            "gasstation_weeks": _gas_weeks(slice_df),
            "distortion_policy": (
                ["jpeg_q50", "gaussian_blur_sigma1", "downscale_2x"] if name == "val_distorted" else None
            ),
            "distortion_note": (
                "Distortions are applied by evaluation code at read time; manifest rows remain clean." if name == "val_distorted" else None
            ),
        }
    active = [item for item in reports.values() if item["status"] != "skip"]
    status = "pass" if active and all(item["status"] == "pass" for item in active) else "fail"
    summary = {
        "status": status,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "split_manifest": str(split_manifest),
        "split_manifest_sha256": manifest_hash(split_manifest),
        "output_dir": str(output_dir),
        "min_slice_rows": int(min_slice_rows),
        "slices": reports,
    }
    write_json(report_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-checked validation slices for C.2 evaluation.")
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=DEFAULT_C2_SPLIT_MANIFEST,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_B2_VALIDATION_SLICE_DIR,
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("sn34_discriminator/artifacts/reports/b2_validation_slices_report.json"),
    )
    parser.add_argument("--min-slice-rows", type=int, default=20)
    args = parser.parse_args()
    report = build_validation_slices(args.split_manifest, args.output_dir, args.report, min_slice_rows=args.min_slice_rows)
    counts = {name: item["rows"] for name, item in report["slices"].items()}
    print(f"validation slices {report['status']}: {counts}")
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
