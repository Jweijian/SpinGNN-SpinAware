#!/bin/bash
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -J Fe8892_spinlen
#SBATCH -t 120:00:00
#SBATCH --output=logs/train-%j.out
#SBATCH --error=logs/train-%j.err

set -euo pipefail
RUN="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
PYTHON_EXE="${PYTHON_EXE:-python}"
mkdir -p "$RUN/logs"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NEQUIP_NUM_TASKS="${SLURM_CPUS_PER_TASK:-8}"
cd "$RUN"
echo "START $(date -Is) on $(hostname)"
"$PYTHON_EXE" source/tools/ci/source_python.py run_full_training.py
echo "TRAIN_AND_HELDOUT_EVALUATION_END $(date -Is)"
