#!/bin/bash
#SBATCH --job-name=logo_ate_s1cmp
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/logo_ate_s1cmp-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/logo_ate_s1cmp-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --account=torch_pr_769_tandon_advanced
#SBATCH --export=ALL

set -euo pipefail

ROOT=/scratch/bj2410/original_NavDP
PYTHON_BIN=/scratch/bj2410/micromamba-root/envs/navdp/bin/python
OUT_DIR=${OUT_DIR:-${ROOT}/outputs/reconstruction_ate}
NUM_TARS=${NUM_TARS:-1}
MAX_SAMPLES=${MAX_SAMPLES:-24}
OFFICIAL_CKPT=${OFFICIAL_CKPT:-${ROOT}/NavDP_clone_zip/huggingface_models/LoGoPlanner/logoplanner_policy.ckpt}

latest_step_ckpt() {
  local dir="$1"
  local pattern="$2"
  local hit
  hit=$(find "${dir}" -maxdepth 1 -type f -name "${pattern}" -printf '%f\n' \
    | sed -n 's/^.*_step\([0-9]\+\)\.pt$/\1 &/p' \
    | sort -n \
    | tail -n 1 \
    | cut -d' ' -f2-)
  if [[ -n "${hit}" ]]; then
    echo "${dir}/${hit}"
  fi
}

DEFAULT_LACT_CKPT=$(latest_step_ckpt "${ROOT}/outputs/height8h_2stage/lact/stage1" "logoplanner_lact_stage1_*_step*.pt")
DEFAULT_TRANSFORMER_CKPT=$(latest_step_ckpt "${ROOT}/outputs/height8h_2stage/transformer/stage1" "logoplanner_transformer_stage1_*_step*.pt")
LACT_CKPT=${LACT_CKPT:-${DEFAULT_LACT_CKPT}}
TRANSFORMER_CKPT=${TRANSFORMER_CKPT:-${DEFAULT_TRANSFORMER_CKPT}}

if [[ -z "${LACT_CKPT}" || ! -f "${LACT_CKPT}" ]]; then
  echo "Missing LACT checkpoint: ${LACT_CKPT}" >&2
  exit 1
fi
if [[ -z "${TRANSFORMER_CKPT}" || ! -f "${TRANSFORMER_CKPT}" ]]; then
  echo "Missing transformer checkpoint: ${TRANSFORMER_CKPT}" >&2
  exit 1
fi
if [[ ! -f "${OFFICIAL_CKPT}" ]]; then
  echo "Missing official checkpoint: ${OFFICIAL_CKPT}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}" "${ROOT}/logs"

TMP_SCRIPT=$(mktemp /tmp/logo_ate_eval_XXXX.py)
cat > "${TMP_SCRIPT}" <<'PY'
import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import torch


def eval_one(repo, ckpt, name, out_path, num_tars, max_samples):
    root = Path("/scratch/bj2410/original_NavDP")
    data = sorted(
        glob.glob(str(root / "datasets/interndata_n1_h08_filtered_copy/vln_n1/traj_data/3dfront_d435i/*.tar.gz"))
    )[:num_tars]
    if not data:
        raise RuntimeError("no training tar found for ATE eval")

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
        max_episodes_per_tar=2,
    )

    model = LoGoPlanner_Policy(memory_size=8, context_size=12, predict_size=24, device=device).to(device)
    missing, unexpected = load_weights_into_model(model, ckpt, map_location=device, strict=False)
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
    result = {
        "name": name,
        "ckpt": ckpt,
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
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-tars", type=int, default=1)
    ap.add_argument("--max-samples", type=int, default=24)
    args = ap.parse_args()
    eval_one(args.repo, args.ckpt, args.name, args.out, args.num_tars, args.max_samples)
PY

run_one() {
  local name="$1"
  local repo="$2"
  local ckpt="$3"
  local out_json="${OUT_DIR}/${name}_ate.json"
  echo "[ATE] ${name} -> ${ckpt}"
  "${PYTHON_BIN}" "${TMP_SCRIPT}" \
    --name "${name}" \
    --repo "${repo}" \
    --ckpt "${ckpt}" \
    --out "${out_json}" \
    --num-tars "${NUM_TARS}" \
    --max-samples "${MAX_SAMPLES}"
}

run_one \
  "official_ckpt" \
  "${ROOT}/NavDP_clone_zip/baselines/logoplanner" \
  "${OFFICIAL_CKPT}"

run_one \
  "lact_stage1_latest" \
  "${ROOT}/NavDP_clone_zip/baselines/logoplanner" \
  "${LACT_CKPT}"

run_one \
  "transformer_stage1_latest" \
  "${ROOT}/NavDP_clone_transformer_baseline/baselines/logoplanner" \
  "${TRANSFORMER_CKPT}"

"${PYTHON_BIN}" - <<'PY'
import glob
import json

paths = sorted(glob.glob("/scratch/bj2410/original_NavDP/outputs/reconstruction_ate/*_ate.json"))
rows = [json.load(open(p, "r", encoding="utf-8")) for p in paths]
rows = sorted(rows, key=lambda x: x["ate_rmse_xyz_m"])
print("\\nATE_RMSE ranking (lower is better):")
for r in rows:
    print(f"{r['name']}: rmse={r['ate_rmse_xyz_m']:.4f} m, mae={r['ate_mae_xyz_m']:.4f} m, frames={r['evaluated_frames']}")
PY

rm -f "${TMP_SCRIPT}"
