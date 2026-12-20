#!/bin/bash
# CPU: exp5 stages "heads", "tables", "figures" — the fusion head for every (eval set, delay, horizon, filter) cell,
# then the tables and figures (~2 h).  Needs exp5_audio_traindev.sbatch and every T-LM cell (train_tlm_cells.sbatch
# array: output/tlm/h<H>/d<D>/merged_frame_probs.pt).
# The same command runs on a laptop.                                 sbatch src/hpc/exp5_heads.sbatch
#   EXTRA_SET="--set SMOKE=True"  (or any --set overrides) is appended to the experiment command, e.g. for a smoke run.
#SBATCH --job-name=exp5_heads
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
python3 src/experiments/exp5_fusion.py --stages heads,tables,figures ${EXTRA_SET:-}
echo EXP5_HEADS_OK
