#!/bin/bash
# GPU: exp7 fine-tune stages, ONE cell -- STAGE=early (F3s + F3c of the cell: one T-LM fine-tune per kind and seed, ~40 min each,
# the (480, 0) cell has 3 seeds), STAGE=depth (F3s at every injection block L x audio block A of the sweep, ~40 min per run),
# STAGE=controls (the T-LM without the staleness clock), STAGE=early_curve (F3s on EARLY_CURVE_N backbone dialogues: the F3s learning curve),
# STAGE=epochs (F3s + F3c of the cell with the F3_LONG recipe, 6 runs per cell), STAGE=state_source (the F3s state-source ablation, 3 runs per arm;
# pass --set STATE_SOURCE_ARMS=["<arm>"] in EXTRA_SET to keep a task under the time limit).
# STAGE=tlm_init (F3s / F3c warm-started from the cell's T-LM; pass --set TLM_INIT_KINDS=["<kind>"] in EXTRA_SET: one kind = 3 runs per task).
# STAGE=lpft (F3c warm-started from the cell's T-LM with the projection probe first, 3 runs per task; cells = TLM_INIT_CELLS),
# STAGE=adapter (the frozen T-LM + audio adapter on the head split; pass --set ADAPTER_VARIANTS=["P"] or ["PL"] in EXTRA_SET: one variant = 3 runs per task).
# Each run = train (src.tlm.train --audio ...) -> evaluate on the 984 test dialogues -> pack (float16) -> sweep with CIs -> run_<tag>.json; finished runs are skipped, so a task can be resubmitted.
# Needs exp7_export.sbatch (audio latents of the train/dev split), the fcall full test dump, the cached Mimi codes (F3c), the
# train/tlm VAD file.  The train/dev latents (17 GB) are preloaded into RAM: keep --mem-per-gpu at 48G.
#     STAGE=early CELL=4 sbatch src/hpc/exp7_train.sbatch         CELL = index into CELLS (early) / DEPTH_CELLS (depth) / CONTROL_CELLS / EARLY_CURVE_CELLS
#     STAGE=early sbatch --array=0-7%4 src/hpc/exp7_train.sbatch   one task per cell
#   EXTRA_SET="--set ..." is appended to the experiment command.
#SBATCH --job-name=exp7_train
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
STAGE=${STAGE:-early}
CELL=${SLURM_ARRAY_TASK_ID:-${CELL:-0}}
case "$STAGE" in early) LIST=CELLS;; depth) LIST=DEPTH_CELLS;; controls) LIST=CONTROL_CELLS;; early_curve) LIST=EARLY_CURVE_CELLS;; epochs) LIST=EPOCHS_CELLS;; state_source) LIST=STATE_SOURCE_CELLS;; tlm_init|lpft) LIST=TLM_INIT_CELLS;; adapter) LIST=ADAPTER_CELLS;; *) echo "unknown STAGE $STAGE"; exit 2;; esac
HD=$(python3 src/experiments/exp7_fusion_depth.py --list ${EXTRA_SET:-} | sed -n "s/^$LIST = //p" | python3 -c "import ast,sys; h,d=ast.literal_eval(sys.stdin.read())[int(sys.argv[1])]; print(f'({h}, {d})')" "$CELL")
echo "stage $STAGE, cell $CELL of $LIST: (horizon ms, delay ms) = $HD"
# the task's cell is the LAST --set so that nothing in EXTRA_SET (e.g. a full cell list) can override it (12 Nov 2026)
python3 src/experiments/exp7_fusion_depth.py --stages "$STAGE" --set DEVICE='"cuda"' ${EXTRA_SET:-} --set "$LIST=[$HD]"
echo EXP7_TRAIN_OK
