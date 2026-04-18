#!/bin/bash
#SBATCH --job-name=logo_tf_s1
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/logo_tf_s1-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/logo_tf_s1-%j.err
#SBATCH --account=torch_pr_637_tandon_priority
#SBATCH --partition=a100_tandon
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=16:00:00

set -euo pipefail

ROOT=/scratch/bj2410/original_NavDP
REPO=${ROOT}/NavDP_clone_transformer_baseline/baselines/logoplanner
DATA_ROOT=${ROOT}/datasets/interndata_n1_h08_filtered_copy
DATA_PATTERN=${DATA_ROOT}/vln_n1/traj_data/3dfront_d435i/*.tar.gz
INIT_CKPT_DEFAULT=${ROOT}/weights/pi3_hf/pi3_stage1_init_prefixed.pt
INIT_CKPT=${INIT_CKPT:-${INIT_CKPT_DEFAULT}}
OUT_DIR=${ROOT}/outputs/height8h_2stage/transformer/stage1
SHARED_EPISODE_CACHE_DIR=${ROOT}/outputs/height8h_2stage/lact/stage1/episode_cache
CACHE_DIR=${CACHE_DIR:-${SHARED_EPISODE_CACHE_DIR}}
INDEX_CACHE_DIR=${OUT_DIR}/index_cache
CKPT=${OUT_DIR}/logoplanner_transformer_stage1_${SLURM_JOB_ID}.pt
PYTHON=/scratch/bj2410/micromamba-root/envs/navdp/bin/python
PYDEPS=${ROOT}/.pydeps_wandb

EPOCHS=${EPOCHS:-999}
BATCH_SIZE=${BATCH_SIZE:-12}
STEP_STRIDE=${STEP_STRIDE:-1}
MAX_EPISODES_PER_TAR=${MAX_EPISODES_PER_TAR:-16}
MAX_TARS=${MAX_TARS:-64}
MAX_STEPS=${MAX_STEPS:-100000}
SAVE_EVERY=${SAVE_EVERY:-1000}
NUM_WORKERS=${NUM_WORKERS:-2}
PREFETCH_FACTOR=${PREFETCH_FACTOR:-2}
LR=${LR:-5e-5}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
LAMBDA_CAMERA=${LAMBDA_CAMERA:-1.0}
LAMBDA_LOCAL=${LAMBDA_LOCAL:-0.1}
LAMBDA_WORLD=${LAMBDA_WORLD:-0.005}
LOCAL_LOSS_CLIP=${LOCAL_LOSS_CLIP:-20.0}
LOCAL_LOSS_BETA=${LOCAL_LOSS_BETA:-0.05}
LOCAL_LOSS_BACKPROP_CAP=${LOCAL_LOSS_BACKPROP_CAP:-20.0}
WORLD_LOSS_CLIP=${WORLD_LOSS_CLIP:-20.0}
WORLD_LOSS_BETA=${WORLD_LOSS_BETA:-0.05}
WORLD_LOSS_BACKPROP_CAP=${WORLD_LOSS_BACKPROP_CAP:-20.0}
TARGET_CAMERA_HEIGHT=${TARGET_CAMERA_HEIGHT:-0.8}
TARGET_CAMERA_PITCH_DEG=${TARGET_CAMERA_PITCH_DEG:-0.0}
CAMERA_HEIGHT_TOL=${CAMERA_HEIGHT_TOL:-0.05}
CAMERA_PITCH_TOL_DEG=${CAMERA_PITCH_TOL_DEG:-3.0}
WANDB_ENABLE=${WANDB_ENABLE:-1}
WANDB_PROJECT=${WANDB_PROJECT:-logoplanner-2stage-transformer}
WANDB_ENTITY=${WANDB_ENTITY:-}
WANDB_MODE=${WANDB_MODE:-online}
WANDB_RUN_NAME=${WANDB_RUN_NAME:-transformer_stage1_${SLURM_JOB_ID}}
LATEST_STEP_CKPT=$(find "${OUT_DIR}" -maxdepth 1 -type f -name 'logoplanner_transformer_stage1_*_step*.pt' -printf '%f\n' \
  | sed -n 's/^.*_step\([0-9]\+\)\.pt$/\1 &/p' \
  | sort -n \
  | tail -n 1 \
  | cut -d' ' -f2-)
if [ -n "${LATEST_STEP_CKPT}" ]; then
  LATEST_STEP_CKPT="${OUT_DIR}/${LATEST_STEP_CKPT}"
fi
RESUME_CKPT=${RESUME_CKPT:-${LATEST_STEP_CKPT}}
RESUME_MODE=${RESUME_MODE:-resume}

mkdir -p "${OUT_DIR}" "${CACHE_DIR}" "${INDEX_CACHE_DIR}" "${ROOT}/logs"
cd "${REPO}"

mapfile -t DATA_FILES < <(compgen -G "${DATA_PATTERN}" | sort)
if [ "${#DATA_FILES[@]}" -eq 0 ]; then
  echo "No training tar.gz files found under ${DATA_PATTERN}" >&2
  exit 1
fi
if [ "${MAX_TARS}" -gt 0 ] && [ "${#DATA_FILES[@]}" -gt "${MAX_TARS}" ]; then
  DATA_FILES=("${DATA_FILES[@]:0:${MAX_TARS}}")
fi

echo "using ${#DATA_FILES[@]} tar files (MAX_TARS=${MAX_TARS})"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [ "${RESUME_MODE}" = "none" ] || [ "${RESUME_CKPT}" = "NONE" ]; then
  RESUME_CKPT=""
fi
if [ -n "${RESUME_CKPT}" ] && [ ! -f "${RESUME_CKPT}" ]; then
  echo "resume checkpoint not found: ${RESUME_CKPT}; fallback to init checkpoint"
  RESUME_CKPT=""
fi

RESUME_STEP=0
if [ -n "${RESUME_CKPT}" ]; then
  if [[ "$(basename "${RESUME_CKPT}")" =~ _step([0-9]+)\.pt$ ]]; then
    RESUME_STEP="${BASH_REMATCH[1]}"
  fi
fi
WORLD_WARMUP_START_STEP=${WORLD_WARMUP_START_STEP:-${RESUME_STEP}}
WORLD_WARMUP_STEPS=${WORLD_WARMUP_STEPS:-4000}
STAGE1_TRAIN_SCOPE=${STAGE1_TRAIN_SCOPE:-paper}

WANDB_ARGS=()
if [ "${WANDB_ENABLE}" = "1" ]; then
  WANDB_ARGS+=(--wandb --wandb-project "${WANDB_PROJECT}" --wandb-mode "${WANDB_MODE}" --wandb-run-name "${WANDB_RUN_NAME}")
  if [ -n "${WANDB_ENTITY}" ]; then
    WANDB_ARGS+=(--wandb-entity "${WANDB_ENTITY}")
  fi
fi

RESUME_ARGS=()
if [ -n "${RESUME_CKPT}" ]; then
  RESUME_ARGS+=(--resume "${RESUME_CKPT}")
fi

PYTHONPATH="${PYDEPS}:${PYTHONPATH:-}" "${PYTHON}" train_logoplanner_stage1.py \
  --data "${DATA_FILES[@]}" \
  --output "${CKPT}" \
  --init-checkpoint "${INIT_CKPT}" \
  "${RESUME_ARGS[@]}" \
  --device cuda:0 \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --max-steps "${MAX_STEPS}" \
  --memory-size 8 \
  --context-size 12 \
  --predict-size 24 \
  --step-stride "${STEP_STRIDE}" \
  --max-episodes-per-tar "${MAX_EPISODES_PER_TAR}" \
  --episode-cache-dir "${CACHE_DIR}" \
  --index-cache-dir "${INDEX_CACHE_DIR}" \
  --target-camera-height "${TARGET_CAMERA_HEIGHT}" \
  --target-camera-pitch-deg "${TARGET_CAMERA_PITCH_DEG}" \
  --camera-height-tol "${CAMERA_HEIGHT_TOL}" \
  --camera-pitch-tol-deg "${CAMERA_PITCH_TOL_DEG}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --num-workers "${NUM_WORKERS}" \
  --prefetch-factor "${PREFETCH_FACTOR}" \
  --grad-clip 1.0 \
  --log-every 10 \
  --save-every "${SAVE_EVERY}" \
  --lambda-camera "${LAMBDA_CAMERA}" \
  --lambda-local "${LAMBDA_LOCAL}" \
  --lambda-world "${LAMBDA_WORLD}" \
  --local-loss-clip "${LOCAL_LOSS_CLIP}" \
  --local-loss-beta "${LOCAL_LOSS_BETA}" \
  --local-loss-backprop-cap "${LOCAL_LOSS_BACKPROP_CAP}" \
  --world-loss-clip "${WORLD_LOSS_CLIP}" \
  --world-loss-beta "${WORLD_LOSS_BETA}" \
  --world-loss-backprop-cap "${WORLD_LOSS_BACKPROP_CAP}" \
  --world-warmup-start-step "${WORLD_WARMUP_START_STEP}" \
  --world-warmup-steps "${WORLD_WARMUP_STEPS}" \
  --stage1-train-scope "${STAGE1_TRAIN_SCOPE}" \
  "${WANDB_ARGS[@]}"

echo "stage1_ckpt=${CKPT}"
