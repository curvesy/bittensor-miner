from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def smoke_config(name: str = "image-detector-dino-smoke", image_size: int = 224) -> dict[str, object]:
    return {
        "name": name,
        "version": "0.1.0",
        "modality": "image",
        "dtype": "float32",
        "preprocessing": {
            "resize": [image_size, image_size],
            "normalize": {
                "mean": [0.430, 0.411, 0.296],
                "std": [0.213, 0.156, 0.143],
            },
        },
        "model": {
            "num_classes": 2,
            "weights_file": "model.safetensors",
            "image_size": image_size,
        },
    }


def write_config(output: Path, config: dict[str, object]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render package model_config.yaml.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", default="image-detector-dino-smoke")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    write_config(args.output, smoke_config(args.name, args.image_size))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
