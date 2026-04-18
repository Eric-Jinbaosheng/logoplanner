#!/bin/bash
#SBATCH --job-name=logo_precache_sf
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/logo_precache_sf-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/logo_precache_sf-%j.err
#SBATCH --account=torch_pr_769_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

set -euo pipefail

ROOT=/scratch/bj2410/original_NavDP
PYTHON=/scratch/bj2410/micromamba-root/envs/navdp/bin/python
SCRIPT=${ROOT}/scripts/precache_softfilter_npz.py

# ── Data source ──
DATA_ROOT=${DATA_ROOT:-${ROOT}/datasets/interndata_n1_h08_filtered_copy}
DATA_PATTERN=${DATA_ROOT}/vln_n1/traj_data/3dfront_d435i

# ── Output ──
OUT_DIR=${OUT_DIR:-${ROOT}/outputs/npz_cache_softfilter_h08}

# ── Soft filter params ──
TARGET_HEIGHT=${TARGET_HEIGHT:-0.8}
HEIGHT_SIGMA=${HEIGHT_SIGMA:-0.15}
TARGET_PITCH_DEG=${TARGET_PITCH_DEG:-0.0}
PITCH_SIGMA_DEG=${PITCH_SIGMA_DEG:-5.0}
MIN_WEIGHT=${MIN_WEIGHT:-0.01}

# ── Other ──
STEP_STRIDE=${STEP_STRIDE:-1}
WORKERS=${WORKERS:-12}

mkdir -p "${OUT_DIR}" "${ROOT}/logs"

echo "=== Pre-cache config ==="
echo "  DATA:          ${DATA_PATTERN}"
echo "  OUT_DIR:       ${OUT_DIR}"
echo "  TARGET_HEIGHT: ${TARGET_HEIGHT}"
echo "  HEIGHT_SIGMA:  ${HEIGHT_SIGMA}"
echo "  TARGET_PITCH:  ${TARGET_PITCH_DEG}"
echo "  PITCH_SIGMA:   ${PITCH_SIGMA_DEG}"
echo "  MIN_WEIGHT:    ${MIN_WEIGHT}"
echo "  WORKERS:       ${WORKERS}"
echo ""

"${PYTHON}" "${SCRIPT}" \
  --data "${DATA_PATTERN}" \
  --out-dir "${OUT_DIR}" \
  --target-height "${TARGET_HEIGHT}" \
  --height-sigma "${HEIGHT_SIGMA}" \
  --target-pitch-deg "${TARGET_PITCH_DEG}" \
  --pitch-sigma-deg "${PITCH_SIGMA_DEG}" \
  --min-weight "${MIN_WEIGHT}" \
  --step-stride "${STEP_STRIDE}" \
  --workers "${WORKERS}"

echo "done: ${OUT_DIR}"
