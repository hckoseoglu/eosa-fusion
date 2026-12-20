#!/bin/bash
# GPU: train/tlm — one T-LM ablation at 0 ms delay (same recipe minus the ablated input) at one horizon, its evaluation on
# both test sets and the packed checkpoint (~30 min on an A40).
#     NAME=ticksonly sbatch src/hpc/train_tlm_ablation.sbatch      # A: ticks only (learned turn-length prior)
#     NAME=ctxticks  sbatch src/hpc/train_tlm_ablation.sbatch      # B: + dialogue context, no current-turn words
#     HORIZON_MS=640 NAME=ticksonly sbatch ...                     # another horizon (default 960 = the report horizon)
# The flags of each ablation are the ABLATIONS setting of src/train/tlm.py.
#   EXTRA_SET="--set SMOKE=True"  (or any --set overrides) is appended to the experiment command, e.g. for a smoke run.
#SBATCH --job-name=train_tlm_ablation
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=06:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
NAME=${NAME:?set NAME=ticksonly|ctxticks}
H=${HORIZON_MS:-960}
FLAGS=$(python3 src/train/tlm.py --list | sed -n "s/^ABLATIONS = //p" | python3 -c "import ast,sys; print(ast.literal_eval(sys.stdin.read())['$NAME'])")
python3 src/train/tlm.py --stages ablations,evaluate,pack --set "ABLATION_HORIZONS_MS=[$H]" --set "ABLATIONS={'$NAME': '$FLAGS'}" --set "DELAYS_MS=[]" --set DEVICE='"cuda"' ${EXTRA_SET:-}
echo TRAIN_TLM_ABLATION_OK
