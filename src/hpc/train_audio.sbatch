#!/bin/bash
# GPU: train/audio — train ONE audio EPA run (the paper's recipe: 50 epochs, early stopping) from the cached Mimi codes.
#     RUN=fcall sbatch src/hpc/train_audio.sbatch     # 10 heads, every horizon (the model exp4 / exp5 use)
#     RUN=fc960 sbatch src/hpc/train_audio.sbatch     # single head at 960 ms, the control vs the released checkpoint
# Needs train_audio_codes.sbatch.   EXTRA_SET="--set EPOCHS=2" (or any --set) is appended, e.g. for a smoke run.
#SBATCH --job-name=train_audio
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=48:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
RUN=${RUN:?set RUN=fcall|fc960}
python3 src/train/audio.py --stages train --set "RUN_NAMES=['$RUN']" --set DEVICE='"cuda"' ${EXTRA_SET:-}
echo TRAIN_AUDIO_OK
