#!/bin/bash
# GPU: train/tlm — the mixed-delay T-LM of ONE horizon (every training turn at one constant delay drawn from
# MIXED_DELAYS_MS), its evaluation at every constant delay on both test sets, and the packed checkpoint (~45 min on an A40:
# the 7 evaluations dominate).
#     sbatch --array=0-9%4 src/hpc/train_tlm_mixed.sbatch       one task per horizon of HORIZONS_MS (src/train/tlm.py settings)
#     HORIZON_MS=960 sbatch src/hpc/train_tlm_mixed.sbatch      one horizon, no array
# Needs data/vad/train_dev_user_turns.json (train_tlm_vad.sbatch) and the exp1 dumps (evaluate).
#   EXTRA_SET="--set SMOKE=True"  (or any --set overrides) is appended to the experiment command, e.g. for a smoke run.
#SBATCH --job-name=train_tlm_mixed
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
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then   # array task -> horizon from the script's own settings
    H=$(python3 src/train/tlm.py --list | sed -n "s/^HORIZONS_MS = //p" | python3 -c "import ast,sys; print(ast.literal_eval(sys.stdin.read())[int(sys.argv[1])])" "$SLURM_ARRAY_TASK_ID")
else
    H=${HORIZON_MS:-960}
fi
echo "mixed-delay model: horizon ${H} ms"
#   STAGES=traindev  (default train_mixed,evaluate,pack): the model over the train/dev dialogues at every delay (exp5's
#   mixed-fusion input, ~35 min per horizon; runs on the packed checkpoint)
python3 src/train/tlm.py --stages ${STAGES:-train_mixed,evaluate,pack} --set "HORIZONS_MS=[$H]" --set "EVAL_MODELS=['h$H/dmix']" --set DEVICE='"cuda"' ${EXTRA_SET:-}
echo TRAIN_TLM_MIXED_OK
