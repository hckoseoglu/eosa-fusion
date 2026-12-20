#!/bin/bash
# GPU: train/tlm — ONE T-LM cell (EPA horizon x constant ASR delay): train, evaluate on both test sets, run over the
# train/dev dialogues for the fusion head (exp5), pack the checkpoint to half precision.  ~35 min on an A40.
#     sbatch --array=0-69%4 src/hpc/train_tlm_cells.sbatch       every cell of HORIZONS_MS x DELAYS_MS (src/train/tlm.py settings):
#                                                                task i -> HORIZONS_MS[i // 7], DELAYS_MS[i % 7]; %4 = 4 at a time
#     sbatch --array=28-34%4 src/hpc/train_tlm_cells.sbatch      e.g. only the h = 960 cells (index 4 of HORIZONS_MS)
#     HORIZON_MS=960 DELAY_MS=240 sbatch src/hpc/train_tlm_cells.sbatch                     one cell, no array
# Needs data/vad/train_dev_user_turns.json (train_tlm_vad.sbatch), the exp1 dumps and data/dump_traindev_meta/
# (exp5_audio_traindev.sbatch).
#   EXTRA_SET="--set SMOKE=True"  (or any --set overrides) is appended to the experiment command, e.g. for a smoke run;
#   STAGES=train,evaluate,pack picks the stages (default train,evaluate,traindev,pack).
#   A seed replicate of some cells (src/train/tlm.py SEED: its own roots output/tlm_s1, results/tlm_s1; scored by exp8, so train + pack only):
#     STAGES=train,pack EXTRA_SET="--set SEED=1 --set HORIZONS_MS=[240,320,480,640] --set DELAYS_MS=[0,240,480]" sbatch --array=0-11%1 src/hpc/train_tlm_cells.sbatch
#SBATCH --job-name=train_tlm_cells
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
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then   # array task -> (horizon, delay) from the experiment's own settings
    read -r H D < <(python3 src/train/tlm.py --list ${EXTRA_SET:-} | python3 -c '
import ast, sys
s = dict(l.split(" = ", 1) for l in sys.stdin.read().splitlines() if " = " in l)
H, D = ast.literal_eval(s["HORIZONS_MS"]), ast.literal_eval(s["DELAYS_MS"])
i = int(sys.argv[1]); print(H[i // len(D)], D[i % len(D)])' "$SLURM_ARRAY_TASK_ID")
else
    H=${HORIZON_MS:-960}; D=${DELAY_MS:-0}
fi
echo "cell: horizon ${H} ms, delay ${D} ms"
# The task's own cell is the LAST --set: a later --set wins, and EXTRA_SET may carry the full HORIZONS_MS / DELAYS_MS lists (12 Nov 2026:
# the clean round's six tasks each trained all six cells into the same folders because the lists in EXTRA_SET came last).
# No ablations and no stream-trained models in a cell's run: evaluate / pack touch the task's cell (and the mixed-delay model of its
# horizon when the root has one), never a stream model another job is still training.
python3 src/train/tlm.py --stages ${STAGES:-train,evaluate,traindev,pack} --set "ABLATIONS={}" --set "STREAM_NAMES=[]" --set DEVICE='"cuda"' ${EXTRA_SET:-} --set "HORIZONS_MS=[$H]" --set "DELAYS_MS=[$D]"
echo TRAIN_TLM_OK
