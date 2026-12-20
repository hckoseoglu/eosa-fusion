#!/bin/bash
# CPU: a bookkeeping stage of one entry script that needs the cluster's output folders but no GPU -- e.g. exp7 `records` (complete the
# fine-tuned T-LMs' run records from their training logs) or the `loss_curves` stage of train/tlm.py and train/audio.py (copy every
# training's loss log next to its tables and draw the training-vs-dev loss figure).  Seconds to minutes.
#     SCRIPT=src/experiments/exp7_fusion_depth.py STAGES=records sbatch src/hpc/cpu_stage.sbatch
#     SCRIPT=src/train/tlm.py STAGES=loss_curves sbatch src/hpc/cpu_stage.sbatch
#   EXTRA_SET="--set ..." is appended to the command (e.g. --set ROUND='"r2"').
#SBATCH --job-name=cpu_stage
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
python3 "${SCRIPT:?set SCRIPT=src/...py}" --stages "${STAGES:?set STAGES=...}" ${EXTRA_SET:-}
echo CPU_STAGE_OK
