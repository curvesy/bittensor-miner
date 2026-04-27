from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .common import write_json
from .test_offline_package import _image_tensor, _load_model


def check_parity(
    reference_package: Path,
    candidate_package: Path,
    batch_size: int = 4,
    tolerance: float = 1e-4,
    dtype: str = "fp32",
) -> dict[str, object]:
    ref_model, ref_config, _ = _load_model(reference_package)
    cand_model, cand_config, _ = _load_model(candidate_package)
    resize = ref_config.get("preprocessing", {}).get("resize", [224, 224])
    if cand_config.get("preprocessing", {}).get("resize", [224, 224]) != resize:
        raise ValueError("reference and candidate preprocessing resize differ")
    x = _image_tensor(batch_size, int(resize[0]), int(resize[1]), torch.device("cpu"))
    if dtype == "fp32":
        context = torch.no_grad()
    elif dtype == "bf16":
        context = torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    else:
        raise ValueError(f"unsupported parity dtype: {dtype}")
    with torch.inference_mode():
        with context:
            ref_logits = ref_model.cpu().eval()(x).float()
            cand_logits = cand_model.cpu().eval()(x).float()
    diff = (ref_logits - cand_logits).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())
    prediction_agreement = float((ref_logits.argmax(1) == cand_logits.argmax(1)).float().mean().item())
    return {
        "status": "pass" if max_abs_diff <= tolerance and prediction_agreement == 1.0 else "fail",
        "reference_package": str(reference_package),
        "candidate_package": str(candidate_package),
        "batch_size": batch_size,
        "dtype": dtype,
        "tolerance": tolerance,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "prediction_agreement": prediction_agreement,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare logits from two rendered packages.")
    parser.add_argument("reference_package", type=Path)
    parser.add_argument("candidate_package", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    report = check_parity(args.reference_package, args.candidate_package, args.batch_size, args.tolerance, args.dtype)
    if args.report:
        write_json(args.report, report)
    print(f"logit parity {report['status']}: max_abs_diff={report['max_abs_diff']}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
