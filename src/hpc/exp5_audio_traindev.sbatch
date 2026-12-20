#!/bin/bash
# GPU: exp5 stage "audio_traindev" — the audio EPA model over the 4,700 train/dev dialogues, in chunks (disk quota),
# resumable.  ~2.5 h on an A40.  Needs the train/dev audio (train_tlm_vad.sbatch).  Its data/dump_traindev_meta/ is also
# the frame grid of src/train/tlm.py's "traindev" stage, so it runs BEFORE the T-LM cells.
#                                                                     sbatch src/hpc/exp5_audio_traindev.sbatch
#   EXTRA_SET="--set SMOKE=True"  (or any --set overrides) is appended to the experiment command, e.g. for a smoke run.
#SBATCH --job-name=exp5_audio_traindev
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
python3 src/experiments/exp5_fusion.py --stages audio_traindev --set DEVICE='"cuda"' ${EXTRA_SET:-}
echo EXP5_AUDIO_TRAINDEV_OK
