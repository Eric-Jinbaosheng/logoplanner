#!/bin/bash
#SBATCH --job-name=add_value_labels
#SBATCH --output=/scratch/bj2410/original_NavDP/logs/add_value_labels-%j.out
#SBATCH --error=/scratch/bj2410/original_NavDP/logs/add_value_labels-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --account=torch_pr_769_tandon_advanced

set -euo pipefail

ROOT=/scratch/bj2410/original_NavDP
PYTHON=/scratch/bj2410/micromamba-root/envs/navdp/bin/python

"${PYTHON}" "${ROOT}/scripts/add_value_labels_to_npz.py" \
  --tar-dir "${ROOT}/datasets/interndata_n1_h08_filtered_copy/vln_n1/traj_data/3dfront_d435i" \
  --npz-dir "${ROOT}/outputs/npz_cache_softfilter_h08" \
  --workers 8
