#!/bin/bash
# GPU: train/audio — the trained audio runs over the eval sets (pipeline dumps, one column per head), slimmed per horizon, and
# the tables (~1 h per run).   Needs the train/audio training runs.
#     sbatch src/hpc/train_audio_infer.sbatch                      # every run of RUNS
#     RUN=fcall sbatch src/hpc/train_audio_infer.sbatch            # one run
#SBATCH --job-name=train_audio_infer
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
SEL=""; [ -n "${RUN:-}" ] && SEL="--set RUN_NAMES=['$RUN']"
#   STAGES=traindev,tables  (default infer,traindev,tables): traindev = the run over the train/dev dialogues from the
#   cached codes, the fusion head's input (minutes on a GPU)
python3 src/train/audio.py --stages ${STAGES:-infer,traindev,tables} $SEL --set DEVICE='"cuda"' ${EXTRA_SET:-}
echo TRAIN_AUDIO_INFER_OK
