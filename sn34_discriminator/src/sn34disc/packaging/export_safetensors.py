from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file


def save_state_dict(state_dict: dict[str, torch.Tensor], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {key: value.detach().cpu().contiguous() for key, value in state_dict.items()}
    save_file(tensors, str(output_path))


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a torch checkpoint state_dict to safetensors.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state_dict, dict):
        raise TypeError("checkpoint must contain a state_dict mapping")
    save_state_dict(state_dict, args.output)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
