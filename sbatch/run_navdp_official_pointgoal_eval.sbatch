#!/bin/bash
#SBATCH --job-name=navdp_official_eval
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/navdp_official_eval-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/navdp_official_eval-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --account=torch_pr_769_tandon_advanced
#SBATCH --export=ALL

set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/scratch/bj2410/original_NavDP}
REPO_DIR=${REPO_DIR:-${ROOT_DIR}/NavDP}
ASSET_REPO=${ASSET_REPO:-${ROOT_DIR}/NavDP}
LOGO_DIR=${LOGO_DIR:-${REPO_DIR}/baselines/logoplanner}
SERVER_PYTHON_BIN=${SERVER_PYTHON_BIN:-/scratch/bj2410/micromamba-root/envs/navdp/bin/python}
EVAL_PYTHON_BIN=${EVAL_PYTHON_BIN:-/scratch/bj2410/micromamba-root/envs/isaaclab/bin/python}
CHECKPOINT=${CHECKPOINT:-${ROOT_DIR}/NavDP_clone_zip/huggingface_models/LoGoPlanner/logoplanner_policy.ckpt}
SCENE_DIR=${SCENE_DIR:-${ASSET_REPO}/assets/scenes/cluttered_easy}
SCENE_INDEX=${SCENE_INDEX:-0}
SCENE_SCALE=${SCENE_SCALE:-1.0}
STOP_THRESHOLD=${STOP_THRESHOLD:--3.0}
NUM_ENVS=${NUM_ENVS:-1}
NUM_EPISODES=${NUM_EPISODES:-20}
SPEED=${SPEED:-0.5}
PORT=${PORT:-21121}
RESULT_DIR=${RESULT_DIR:-${ROOT_DIR}/outputs/navdp_official_pointgoal}
LOG_DIR=${LOG_DIR:-${ROOT_DIR}/logs}
LABEL=${LABEL:-navdp_official_pointgoal}
EVAL_RUNS_DIR=${EVAL_RUNS_DIR:-${ROOT_DIR}/outputs/eval_runs}
EVAL_EXTRA_ARGS=${EVAL_EXTRA_ARGS:-}

mkdir -p "${RESULT_DIR}" "${LOG_DIR}" "${EVAL_RUNS_DIR}"

export PYTHONPATH="${LOGO_DIR}:${LOGO_DIR}/Pi3:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/scratch/bj2410/.huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch/bj2410/.cache}"
export TORCH_HOME="${TORCH_HOME:-/scratch/bj2410/.cache/torch}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OMNI_KIT_ACCEPT_EULA=YES

SERVER_LOG="${LOG_DIR}/${LABEL}_server-${SLURM_JOB_ID}.log"
EVAL_LOG="${LOG_DIR}/${LABEL}_eval-${SLURM_JOB_ID}.log"
SUMMARY_JSON="${RESULT_DIR}/${LABEL}_${SLURM_JOB_ID}.json"
METRIC_COPY="${RESULT_DIR}/${LABEL}_metric_${SLURM_JOB_ID}.csv"
EVAL_WORKDIR="${EVAL_RUNS_DIR}/${LABEL}_${SLURM_JOB_ID}"
SERVER_PID=""

wait_for_server() {
  "${SERVER_PYTHON_BIN}" - <<PY
import socket, time
host = "127.0.0.1"
port = int("${PORT}")
deadline = time.time() + 180
last_err = None
while time.time() < deadline:
    sock = socket.socket()
    sock.settimeout(1.0)
    try:
        sock.connect((host, port))
        sock.close()
        raise SystemExit(0)
    except OSError as exc:
        last_err = exc
        time.sleep(1.0)
    finally:
        try:
            sock.close()
        except Exception:
            pass
raise SystemExit(f"server did not become ready in time: {last_err}")
PY
}

latest_metric_csv() {
  "${SERVER_PYTHON_BIN}" - <<PY
from pathlib import Path
repo = Path("${EVAL_WORKDIR}")
files = sorted(repo.glob("pointgoal_logoplanner_*/*/metric.csv"), key=lambda p: p.stat().st_mtime)
if not files:
    raise SystemExit("no metric.csv found")
print(files[-1])
PY
}

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" || true
    wait "${SERVER_PID}" || true
  fi
}
trap cleanup EXIT

cd "${REPO_DIR}"
mkdir -p "${EVAL_WORKDIR}"
ln -sfn "${REPO_DIR}/assets" "${EVAL_WORKDIR}/assets"

CUDA_VISIBLE_DEVICES=0 "${SERVER_PYTHON_BIN}" "${LOGO_DIR}/logoplanner_server.py" \
  --port "${PORT}" \
  --checkpoint "${CHECKPOINT}" \
  > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

wait_for_server

rm -rf "${EVAL_WORKDIR}/pointgoal_logoplanner_"*
(
cd "${EVAL_WORKDIR}"
CUDA_VISIBLE_DEVICES=0 "${EVAL_PYTHON_BIN}" "${REPO_DIR}/eval_pointgoal_wheeled.py" \
  --scene_dir "${SCENE_DIR}" \
  --scene_index "${SCENE_INDEX}" \
  --scene_scale "${SCENE_SCALE}" \
  --stop_threshold "${STOP_THRESHOLD}" \
  --num_envs "${NUM_ENVS}" \
  --num_episodes "${NUM_EPISODES}" \
  --speed "${SPEED}" \
  --port "${PORT}" \
  ${EVAL_EXTRA_ARGS} \
  > "${EVAL_LOG}" 2>&1
)

METRIC_CSV="$(latest_metric_csv)"
cp "${METRIC_CSV}" "${METRIC_COPY}"

"${SERVER_PYTHON_BIN}" "${ROOT_DIR}/analyze_pointgoal_metrics.py" \
  --input "${LABEL}=${METRIC_COPY}" \
  --output "${SUMMARY_JSON}"
