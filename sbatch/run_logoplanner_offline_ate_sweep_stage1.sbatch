#!/bin/bash
#SBATCH --job-name=logo_ate_sweep_s1
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/logo_ate_sweep_s1-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/logo_ate_sweep_s1-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --account=torch_pr_769_tandon_advanced
#SBATCH --export=ALL

set -euo pipefail

ROOT=/scratch/bj2410/original_NavDP
PYTHON_BIN=/scratch/bj2410/micromamba-root/envs/navdp/bin/python
OUT_DIR=${OUT_DIR:-${ROOT}/outputs/reconstruction_ate_sweep_stage1}
NUM_TARS=${NUM_TARS:-4}
MAX_SAMPLES=${MAX_SAMPLES:-200}
STEP_LIST=${STEP_LIST:-10000,20000,30000,34000,40000}
OFFICIAL_CKPT=${OFFICIAL_CKPT:-${ROOT}/NavDP_clone_zip/huggingface_models/LoGoPlanner/logoplanner_policy.ckpt}

mkdir -p "${OUT_DIR}" "${ROOT}/logs"

TMP_SCRIPT=$(mktemp /tmp/logo_ate_sweep_stage1_XXXX.py)
cat > "${TMP_SCRIPT}" <<'PY'
import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import torch


ROOT = Path("/scratch/bj2410/original_NavDP")


def parse_steps(step_csv: str):
    steps = []
    for p in step_csv.split(","):
        p = p.strip()
        if not p:
            continue
        try:
            steps.append(int(p))
        except ValueError:
            pass
    return sorted(set(steps))


def pick_ckpts(ckpt_dir: Path, pattern: str, step_list: list[int]):
    all_ckpts = sorted(ckpt_dir.glob(pattern))
    step_to_ckpt = {}
    for p in all_ckpts:
        name = p.name
        if "_step" not in name or not name.endswith(".pt"):
            continue
        try:
            step = int(name.rsplit("_step", 1)[1].replace(".pt", ""))
        except Exception:
            continue
        step_to_ckpt[step] = p
    if not step_to_ckpt:
        return []
    chosen = []
    for s in step_list:
        if s in step_to_ckpt:
            chosen.append((s, step_to_ckpt[s]))
    latest_step = max(step_to_ckpt.keys())
    if all(s != latest_step for s, _ in chosen):
        chosen.append((latest_step, step_to_ckpt[latest_step]))
    return chosen


def eval_one(repo, ckpt, name, num_tars, max_samples):
    data = sorted(
        glob.glob(str(ROOT / "datasets/interndata_n1_h08_filtered_copy/vln_n1/traj_data/3dfront_d435i/*.tar.gz"))
    )[:num_tars]
    if not data:
        raise RuntimeError("no tar files found")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    sys.path.insert(0, repo)
    sys.path.insert(0, os.path.join(repo, "Pi3"))

    from dataset_interndata_n1 import InternDataN1TarDataset
    from policy_network import LoGoPlanner_Policy
    from checkpoint_utils import load_weights_into_model

    ds = InternDataN1TarDataset(
        data,
        memory_size=8,
        context_size=12,
        predict_size=24,
        depth_scale=1000.0,
        step_stride=1,
        max_episodes_per_tar=4,
    )

    model = LoGoPlanner_Policy(memory_size=8, context_size=12, predict_size=24, device=device).to(device)
    missing, unexpected = load_weights_into_model(model, str(ckpt), map_location=device, strict=False)
    model.eval()

    sq_err_sum = 0.0
    abs_err_sum = 0.0
    count = 0

    with torch.no_grad():
        n = min(len(ds), max_samples)
        for i in range(n):
            s = ds[i]
            context_rgbd = s["context_rgbd"].unsqueeze(0).to(device)
            target_cam = s["target_camera_pose"].unsqueeze(0).to(device)
            _, geom = model.state_encoder(context_rgbd[..., :3], context_rgbd[..., 3:4])
            pred_cam = geom[0]
            err = torch.linalg.norm(pred_cam[..., :3] - target_cam[..., :3], dim=-1)
            sq_err_sum += float((err ** 2).sum().item())
            abs_err_sum += float(err.sum().item())
            count += int(err.numel())

    rmse = math.sqrt(sq_err_sum / max(count, 1))
    mae = abs_err_sum / max(count, 1)
    return {
        "name": name,
        "ckpt": str(ckpt),
        "repo": repo,
        "evaluated_frames": count,
        "ate_rmse_xyz_m": rmse,
        "ate_mae_xyz_m": mae,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "device": device,
        "num_tars": len(data),
        "max_samples": max_samples,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-tars", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--step-list", type=str, default="10000,20000,30000,34000,40000")
    ap.add_argument("--official-ckpt", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = parse_steps(args.step_list)

    jobs = []
    jobs.append(
        (
            "official_ckpt",
            str(ROOT / "NavDP_clone_zip/baselines/logoplanner"),
            Path(args.official_ckpt),
        )
    )

    lact_ckpts = pick_ckpts(
        ROOT / "outputs/height8h_2stage/lact/stage1",
        "logoplanner_lact_stage1_*_step*.pt",
        steps,
    )
    for s, p in lact_ckpts:
        jobs.append((f"lact_stage1_step{s}", str(ROOT / "NavDP_clone_zip/baselines/logoplanner"), p))

    tf_ckpts = pick_ckpts(
        ROOT / "outputs/height8h_2stage/transformer/stage1",
        "logoplanner_transformer_stage1_*_step*.pt",
        steps,
    )
    for s, p in tf_ckpts:
        jobs.append((f"transformer_stage1_step{s}", str(ROOT / "NavDP_clone_transformer_baseline/baselines/logoplanner"), p))

    rows = []
    for name, repo, ckpt in jobs:
        print(f"[RUN] {name} -> {ckpt}", flush=True)
        row = eval_one(repo, ckpt, name, args.num_tars, args.max_samples)
        rows.append(row)
        (out_dir / f"{name}_ate.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(json.dumps(row, indent=2), flush=True)

    rows_sorted = sorted(rows, key=lambda r: r["ate_rmse_xyz_m"])
    (out_dir / "summary_all.json").write_text(json.dumps(rows_sorted, indent=2), encoding="utf-8")

    best = {}
    for r in rows_sorted:
        if r["name"].startswith("lact_stage1_") and "lact" not in best:
            best["lact"] = r
        if r["name"].startswith("transformer_stage1_") and "transformer" not in best:
            best["transformer"] = r
    (out_dir / "summary_best_stage1.json").write_text(json.dumps(best, indent=2), encoding="utf-8")

    print("\n=== Best Stage1 by ATE RMSE ===")
    for k in ("lact", "transformer"):
        if k in best:
            b = best[k]
            print(f"{k}: {b['name']} rmse={b['ate_rmse_xyz_m']:.6f} ckpt={b['ckpt']}")

    print("\n=== Overall Ranking ===")
    for r in rows_sorted:
        print(f"{r['name']}: rmse={r['ate_rmse_xyz_m']:.6f}, mae={r['ate_mae_xyz_m']:.6f}")


if __name__ == "__main__":
    main()
PY

"${PYTHON_BIN}" "${TMP_SCRIPT}" \
  --out-dir "${OUT_DIR}" \
  --num-tars "${NUM_TARS}" \
  --max-samples "${MAX_SAMPLES}" \
  --step-list "${STEP_LIST}" \
  --official-ckpt "${OFFICIAL_CKPT}"

rm -f "${TMP_SCRIPT}"

