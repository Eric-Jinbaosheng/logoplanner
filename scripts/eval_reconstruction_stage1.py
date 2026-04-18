"""
Evaluate stage1 3D reconstruction quality: local points + world points.

Metrics per checkpoint:
  - local_points_l1   : mean |pred - gt| on valid (depth>0) pixels
  - local_points_l2   : RMSE on valid pixels
  - world_points_l1   : mean |pred - gt| on valid pixels
  - world_points_l2   : RMSE on valid pixels
  - camera_rmse       : ATE RMSE (for reference)

Usage:
    python eval_reconstruction_stage1.py \
        --checkpoints official:/path/to/ckpt,lact_20k:/path/to/ckpt \
        --data /path/to/tars \
        --num-tars 8 --max-samples 200
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch


def build_eval_dataset(data_pattern: str, num_tars: int, max_samples: int):
    root = Path("/scratch/bj2410/original_NavDP")
    if data_pattern:
        data = sorted(glob.glob(data_pattern))
    else:
        data = sorted(glob.glob(
            str(root / "datasets/interndata_n1_h08_filtered_copy/vln_n1/traj_data/3dfront_d435i/*.tar.gz")
        ))
    data = data[:num_tars]
    if not data:
        raise RuntimeError("no tar files found for reconstruction eval")

    from dataset_interndata_n1 import InternDataN1TarDataset
    ds = InternDataN1TarDataset(
        data,
        memory_size=8,
        context_size=12,
        predict_size=24,
        depth_scale=1000.0,
        step_stride=1,
        max_episodes_per_tar=4,
    )
    return ds


def eval_one(repo: str, ckpt: str, name: str, ds, device: str, max_samples: int = 500,
             use_clamped_geometry: bool = False) -> dict:
    # Remove cached modules so we reload from the correct repo each time
    for mod_name in list(sys.modules.keys()):
        if mod_name in ("policy_network", "checkpoint_utils", "geometry_model",
                        "geometry_model_clamped", "lact_decoder") or mod_name.startswith("Pi3"):
            del sys.modules[mod_name]

    # Put this repo's paths at the front
    pi3_path = os.path.join(repo, "Pi3")
    for p in (pi3_path, repo):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    # If clamped geometry requested and available, swap it in before importing policy_network
    if use_clamped_geometry:
        clamped_path = os.path.join(repo, "geometry_model_clamped.py")
        if os.path.exists(clamped_path):
            import importlib.util
            spec = importlib.util.spec_from_file_location("geometry_model", clamped_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["geometry_model"] = mod
            spec.loader.exec_module(mod)
            print(f"  [{name}] using clamped geometry_model", flush=True)

    from policy_network import LoGoPlanner_Policy
    from checkpoint_utils import load_weights_into_model

    model = LoGoPlanner_Policy(memory_size=8, context_size=12, predict_size=24, device=device).to(device)
    missing, unexpected = load_weights_into_model(model, ckpt, map_location=device, strict=False)
    if missing or unexpected:
        print(f"  [{name}] missing_keys ({len(missing)}): {missing[:15]}", flush=True)
        print(f"  [{name}] unexpected_keys ({len(unexpected)}): {unexpected}", flush=True)
    model.eval()

    # Accumulators
    cam_sq_sum = 0.0
    cam_abs_sum = 0.0
    cam_count = 0

    local_l1_sum = 0.0
    local_sq_sum = 0.0
    local_count = 0

    world_l1_sum = 0.0
    world_sq_sum = 0.0
    world_count = 0

    n = min(len(ds), max_samples)
    with torch.no_grad():
        for i in range(n):
            s = ds[i]
            context_rgbd = s["context_rgbd"].unsqueeze(0).to(device)
            target_cam = s["target_camera_pose"].unsqueeze(0).to(device)
            target_local = s["target_local_points"].unsqueeze(0).to(device)
            target_world = s["target_world_points"].unsqueeze(0).to(device)

            _, geom = model.state_encoder(context_rgbd[..., :3], context_rgbd[..., 3:4])
            pred_cam, pred_local, pred_world = geom

            # Camera pose error (ATE for reference)
            cam_err = torch.linalg.norm(pred_cam[..., :3] - target_cam[..., :3], dim=-1)
            cam_sq_sum += float((cam_err ** 2).sum().item())
            cam_abs_sum += float(cam_err.sum().item())
            cam_count += int(cam_err.numel())

            # Local points error (only on valid depth pixels: target depth > 0)
            valid_local = target_local[..., 2] > 0  # z > 0 means valid depth
            if valid_local.any():
                diff_local = (pred_local - target_local)[valid_local.unsqueeze(-1).expand_as(pred_local)]
                diff_local = diff_local.reshape(-1, 3)
                l1_local = diff_local.abs().sum(-1)  # per-pixel L1
                l2_local = torch.linalg.norm(diff_local, dim=-1)  # per-pixel L2
                local_l1_sum += float(l1_local.sum().item())
                local_sq_sum += float((l2_local ** 2).sum().item())
                local_count += int(l1_local.numel())

            # World points error (only on valid depth pixels)
            valid_world = target_world[..., 2] != 0  # invalid pixels are zeroed
            # Use same mask as local for consistency
            if valid_local.any():
                diff_world = (pred_world - target_world)[valid_local.unsqueeze(-1).expand_as(pred_world)]
                diff_world = diff_world.reshape(-1, 3)
                l1_world = diff_world.abs().sum(-1)
                l2_world = torch.linalg.norm(diff_world, dim=-1)
                world_l1_sum += float(l1_world.sum().item())
                world_sq_sum += float((l2_world ** 2).sum().item())
                world_count += int(l1_world.numel())

            if (i + 1) % 50 == 0:
                print(f"  [{name}] {i+1}/{n}", flush=True)

    result = {
        "name": name,
        "ckpt": ckpt,
        "repo": repo,
        "evaluated_samples": n,
        "camera_rmse_m": math.sqrt(cam_sq_sum / max(cam_count, 1)),
        "camera_mae_m": cam_abs_sum / max(cam_count, 1),
        "camera_frames": cam_count,
        "local_points_l1_m": local_l1_sum / max(local_count, 1),
        "local_points_rmse_m": math.sqrt(local_sq_sum / max(local_count, 1)),
        "local_points_valid_pixels": local_count,
        "world_points_l1_m": world_l1_sum / max(world_count, 1),
        "world_points_rmse_m": math.sqrt(world_sq_sum / max(world_count, 1)),
        "world_points_valid_pixels": world_count,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=str, required=True,
                        help="Comma-separated name:path pairs, e.g. 'official:/path/a.ckpt,lact_20k:/path/b.pt'")
    parser.add_argument("--repos", type=str, default="",
                        help="Comma-separated name:repo pairs for non-default repos (e.g. 'transformer:/path/to/repo')")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--num-tars", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--clamped", action="store_true", default=False,
                        help="Use clamped geometry_model to avoid exp overflow")
    args = parser.parse_args()

    root = Path("/scratch/bj2410/original_NavDP")
    default_repo = str(root / "logoplanner_github_fresh/baselines/logoplanner")

    # Parse repo overrides
    repo_map = {}
    if args.repos:
        for item in args.repos.split(","):
            if ":" in item:
                k, v = item.split(":", 1)
                repo_map[k.strip()] = v.strip()

    # Parse checkpoints
    ckpt_list = []
    for item in args.checkpoints.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            name, path = item.split(":", 1)
        else:
            name = Path(item).stem
            path = item
        repo = repo_map.get(name, default_repo)
        ckpt_list.append((name.strip(), path.strip(), repo))

    if not ckpt_list:
        print("No checkpoints specified.", file=sys.stderr)
        sys.exit(1)

    # Build dataset once
    sys.path.insert(0, default_repo)
    sys.path.insert(0, os.path.join(default_repo, "Pi3"))
    ds = build_eval_dataset(args.data, args.num_tars, args.max_samples)
    print(f"Eval dataset: {len(ds)} samples from {args.num_tars} tars\n", flush=True)

    results = []
    for name, ckpt_path, repo in ckpt_list:
        print(f"[EVAL] {name} -> {ckpt_path}", flush=True)
        r = eval_one(repo, ckpt_path, name, ds, args.device, max_samples=args.max_samples,
                     use_clamped_geometry=args.clamped)
        results.append(r)
        print(json.dumps(r, indent=2), flush=True)
        print("", flush=True)

    # Ranking
    print("\n=== Reconstruction Ranking (lower is better) ===")
    results_sorted = sorted(results, key=lambda x: x["local_points_rmse_m"])
    for r in results_sorted:
        print(f"  {r['name']:30s}  cam_rmse={r['camera_rmse_m']:.4f}m  "
              f"local_l1={r['local_points_l1_m']:.4f}m  local_rmse={r['local_points_rmse_m']:.4f}m  "
              f"world_l1={r['world_points_l1_m']:.4f}m  world_rmse={r['world_points_rmse_m']:.4f}m")

    # Save results
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in results:
            p = out_dir / f"{r['name']}_recon.json"
            p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"\nSaved to {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
