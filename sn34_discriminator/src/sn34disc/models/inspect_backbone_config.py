from __future__ import annotations

import argparse
from pathlib import Path

from sn34disc.data.common import write_json
from sn34disc.models.dinov3_binary import inspect_backbone


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect DINOv3 backbone config and preprocessing.")
    parser.add_argument("model_name")
    parser.add_argument("--report", type=Path, default=Path("sn34_discriminator/artifacts/reports/dinov3_backbone_inspect.json"))
    args = parser.parse_args()
    spec = inspect_backbone(args.model_name, token=True)
    payload = {
        "status": "pass",
        "model_name": spec.model_name,
        "image_mean": spec.image_mean,
        "image_std": spec.image_std,
        "image_size": spec.image_size,
        "hidden_size": spec.hidden_size,
    }
    write_json(args.report, payload)
    print(f"wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
