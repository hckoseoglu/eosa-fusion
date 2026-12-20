#!/bin/bash
# GPU: train/audio — cache the frozen Mimi codes of every test and train/dev dialogue once (~3 h on an A40, < 1 GB) and write
# the pipeline's processed_{train,val}.json.  Needs exp1 (data/dump_full) and exp5 audio_traindev (data/dump_traindev_meta).
#     sbatch src/hpc/train_audio_codes.sbatch
#SBATCH --job-name=train_audio_codes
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
python3 src/train/audio.py --stages codes,splits --set DEVICE='"cuda"' ${EXTRA_SET:-}
echo TRAIN_AUDIO_CODES_OK
