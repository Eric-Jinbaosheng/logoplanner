#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Pi3 safetensors weights into a LoGoPlanner stage1 init checkpoint."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to Pi3 model.safetensors")
    parser.add_argument("--output", type=Path, required=True, help="Output .pt checkpoint path")
    parser.add_argument(
        "--prefix",
        type=str,
        default="state_encoder.",
        help="Prefix added to every key to match LoGoPlanner policy layout",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    src = load_safetensors(str(args.input))
    mapped = {f"{args.prefix}{k}": v for k, v in src.items()}

    payload = {
        "model": mapped,
        "meta": {
            "source": str(args.input),
            "format": "pi3_safetensors_to_logoplanner_stage1",
            "num_tensors": len(mapped),
            "prefix": args.prefix,
        },
    }
    torch.save(payload, args.output)

    print(f"saved: {args.output}")
    print(f"num_tensors: {len(mapped)}")


if __name__ == "__main__":
    main()
