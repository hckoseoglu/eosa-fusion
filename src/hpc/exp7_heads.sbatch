#!/bin/bash
# GPU: exp7, ONE cell of the fusion-depth ladder -- the cell's T-LM states (export_text: test + train/dev, ~17 GB, ~20 min),
# then F0 / audio-only / T-LM-only and F1 / F2 x seeds (heads: fit on the train split, early stopping on dev, sweep on the
# 984 test dialogues with per-turn outcomes and bootstrap CIs; several hours), tables copied to results/fusion_depth/cells/;
# the text states are deleted at the end.  Needs exp7_export.sbatch (audio latents, pinned ids), the cell's T-LM with
# merged_frame_probs.pt (train/tlm) and the fcall dumps (train/audio).  At most 4 cells at once (disk: 17 GB each).
#     sbatch --array=0-7%4 --dependency=afterok:<exp7_export job> src/hpc/exp7_heads.sbatch   one task per cell of CELLS
#     CELL=4 sbatch src/hpc/exp7_heads.sbatch                                                 one cell (index into CELLS), no array
#   EXTRA_SET="--set SEEDS=[0]"  (or any --set overrides) is appended to the experiment command.
#   Never run two heads jobs on the SAME cell at once (e.g. two learning-curve arrays with --array ...%1 advance in lockstep): the
#   first to finish deletes the cell's text states and the other dies in its last prediction (13 Nov 2026, 34606 / 34607).  Put the
#   variants of one cell into one job (chain them with --dependency) or run them as separate arrays one after the other.
#SBATCH --job-name=exp7_heads
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=16:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CELL=${SLURM_ARRAY_TASK_ID:-${CELL:-0}}
HD=$(python3 src/experiments/exp7_fusion_depth.py --list ${EXTRA_SET:-} | sed -n "s/^CELLS = //p" | python3 -c "import ast,sys; h,d=ast.literal_eval(sys.stdin.read())[int(sys.argv[1])]; print(f'({h}, {d})')" "$CELL")
echo "cell $CELL: (horizon ms, delay ms) = $HD"
# the task's cell is the LAST --set so that nothing in EXTRA_SET (e.g. a full cell list) can override it (12 Nov 2026)
python3 src/experiments/exp7_fusion_depth.py --stages export_text,heads --set DEVICE='"cuda"' ${EXTRA_SET:-} --set "CELLS=[$HD]"
echo EXP7_HEADS_OK
