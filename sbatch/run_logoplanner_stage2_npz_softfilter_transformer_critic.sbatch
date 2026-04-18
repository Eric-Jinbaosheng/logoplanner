#!/bin/bash
#SBATCH --job-name=logo_tf_s2_critic
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/logo_tf_s2_critic-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/logo_tf_s2_critic-%j.err
#SBATCH --account=torch_pr_769_tandon_advanced
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=16:00:00

set -euo pipefail

ROOT=/scratch/bj2410/original_NavDP
REPO=${ROOT}/NavDP_clone_transformer_baseline/baselines/logoplanner
NPZ_DIR=${NPZ_DIR:-${ROOT}/outputs/npz_cache_softfilter_h08}
STAGE1_DIR=${ROOT}/outputs/softfilter_2stage/transformer/stage1
OUT_DIR=${ROOT}/outputs/softfilter_2stage/transformer/stage2_critic
CKPT=${OUT_DIR}/logoplanner_tf_s2_critic_${SLURM_JOB_ID}.pt
PYTHON=/scratch/bj2410/micromamba-root/envs/navdp/bin/python
PYDEPS=${ROOT}/.pydeps_wandb

# Auto-find latest stage1 checkpoint
STAGE1_CKPT=${STAGE1_CKPT:-$(find "${STAGE1_DIR}" -maxdepth 1 -type f -name '*.pt' -printf '%T@ %p\n' 2>/dev/null \
  | sort -n | tail -1 | cut -d' ' -f2- || true)}
if [ -z "${STAGE1_CKPT}" ] || [ ! -f "${STAGE1_CKPT}" ]; then
  echo "ERROR: No stage1 checkpoint found in ${STAGE1_DIR}" >&2
  exit 1
fi
echo "Using stage1 checkpoint: ${STAGE1_CKPT}"

EPOCHS=${EPOCHS:-999}
BATCH_SIZE=${BATCH_SIZE:-4}
MAX_STEPS=${MAX_STEPS:-50000}
SAVE_EVERY=${SAVE_EVERY:-1000}
NUM_WORKERS=${NUM_WORKERS:-4}
LR=${LR:-1e-4}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
LAMBDA_NOISE=${LAMBDA_NOISE:-1.0}
LAMBDA_CAMERA=${LAMBDA_CAMERA:-0.0}
LAMBDA_LOCAL=${LAMBDA_LOCAL:-0.0}
LAMBDA_WORLD=${LAMBDA_WORLD:-0.0}
LAMBDA_VALUE=${LAMBDA_VALUE:-0.1}
WANDB_ENABLE=${WANDB_ENABLE:-1}
WANDB_PROJECT=${WANDB_PROJECT:-logoplanner-softfilter-stage2-critic}
WANDB_ENTITY=${WANDB_ENTITY:-}
WANDB_MODE=${WANDB_MODE:-online}
WANDB_RUN_NAME=${WANDB_RUN_NAME:-tf_s2_critic_${SLURM_JOB_ID}}
export WANDB_API_KEY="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"

mkdir -p "${OUT_DIR}" "${ROOT}/logs"
cd "${REPO}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

WANDB_ARGS=()
if [ "${WANDB_ENABLE}" = "1" ]; then
  WANDB_ARGS+=(--wandb --wandb-project "${WANDB_PROJECT}" --wandb-mode "${WANDB_MODE}" --wandb-run-name "${WANDB_RUN_NAME}")
  if [ -n "${WANDB_ENTITY}" ]; then
    WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
  fi
fi

PYTHONPATH="${PYDEPS}:${PYTHONPATH:-}" "${PYTHON}" train_logoplanner_stage2.py \
  --data "${NPZ_DIR}" \
  --dataset-format npz_softfilter \
  --npz-dir "${NPZ_DIR}" \
  --manifest-name manifest_with_values.pkl \
  --output "${CKPT}" \
  --stage1-checkpoint "${STAGE1_CKPT}" \
  --device cuda:0 \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --max-steps "${MAX_STEPS}" \
  --memory-size 8 \
  --context-size 12 \
  --predict-size 24 \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --num-workers "${NUM_WORKERS}" \
  --grad-clip 1.0 \
  --log-every 10 \
  --save-every "${SAVE_EVERY}" \
  --lambda-noise "${LAMBDA_NOISE}" \
  --lambda-camera "${LAMBDA_CAMERA}" \
  --lambda-local "${LAMBDA_LOCAL}" \
  --lambda-world "${LAMBDA_WORLD}" \
  --lambda-value "${LAMBDA_VALUE}" \
  --lact-inner-steps 1 \
  --freeze-state-encoder \
  --freeze-rgbd-encoder \
  "${WANDB_ARGS[@]}"

echo "stage2_ckpt=${CKPT}"
