#!/bin/bash
# GPU: exp1 — the audio EPA model over the pinned 50 and the full test set, dumps, slim copies, tables, figures.
#                                                                     sbatch src/hpc/exp1_audio_epa.sbatch
#   EXTRA_SET="--set SMOKE=True"  (or any --set overrides) is appended to the experiment command, e.g. for a smoke run.
#SBATCH --job-name=exp1_audio_epa
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=08:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 src/experiments/exp1_audio_epa.py --set DEVICE='"cuda"' ${EXTRA_SET:-}
echo EXP1_OK
