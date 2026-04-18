#!/bin/bash
#SBATCH --job-name=logo_recon_s1
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/logo_recon_s1-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/logo_recon_s1-%j.err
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
SCRIPT=${ROOT}/scripts/eval_reconstruction_stage1.py
OUT_DIR=${OUT_DIR:-${ROOT}/outputs/reconstruction_eval_stage1_gh_clamped}
NUM_TARS=${NUM_TARS:-4}
MAX_SAMPLES=${MAX_SAMPLES:-100}

# --- Official checkpoint ---
OFFICIAL=${ROOT}/NavDP_clone_zip/huggingface_models/LoGoPlanner/logoplanner_policy.ckpt

# --- height8h stage1 checkpoints ---
H8H_LACT_49K=${ROOT}/outputs/height8h_2stage/lact/stage1/logoplanner_lact_stage1_6274342_step49000.pt
H8H_TF_58K=${ROOT}/outputs/height8h_2stage/transformer/stage1/logoplanner_transformer_stage1_6274343_step58000.pt

# --- softfilter stage1 checkpoints (new, for stage2) ---
SF_LACT_49K=${ROOT}/outputs/softfilter_2stage/lact/stage1/logoplanner_lact_s1sf_6367969_step49000.pt
SF_TF_49K=${ROOT}/outputs/softfilter_2stage/transformer/stage1/logoplanner_tf_s1sf_6367970_step49000.pt

GH_REPO=${ROOT}/logoplanner_github_fresh/baselines/logoplanner
TF_REPO=${ROOT}/NavDP_clone_transformer_baseline/baselines/logoplanner

mkdir -p "${OUT_DIR}" "${ROOT}/logs"

"${PYTHON_BIN}" "${SCRIPT}" \
  --checkpoints "official:${OFFICIAL},h8h_lact_49k:${H8H_LACT_49K},h8h_tf_58k:${H8H_TF_58K},sf_lact_49k:${SF_LACT_49K},sf_tf_49k:${SF_TF_49K}" \
  --repos "official:${TF_REPO},h8h_lact_49k:${GH_REPO},sf_lact_49k:${GH_REPO},h8h_tf_58k:${TF_REPO},sf_tf_49k:${TF_REPO}" \
  --num-tars "${NUM_TARS}" \
  --max-samples "${MAX_SAMPLES}" \
  --out-dir "${OUT_DIR}" \
  --clamped
