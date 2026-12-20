#!/bin/bash
# GPU: exp7 export_audio, once -- pins results/selected_984_dialogues.txt and writes the matched audio model's 1024-d pre-head
# state of every train/dev frame (src/train/audio.py traindev --set LATENT=True: ~25 min, ~19 GB under
# output/audio_train/latent_fcall_traindev/).  Needs the fcall run and its train/dev dump (train_audio*.sbatch) and the
# cached train/dev codes.  Check `hpc quota` first (the cluster holds ~66 GB already).
#     sbatch src/hpc/exp7_export.sbatch                      (STAGE=export_fold for the state-source ablation's extra exports)
#   EXTRA_SET="--set ..." is appended to the experiment command.
#SBATCH --job-name=exp7_export
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=03:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 src/experiments/exp7_fusion_depth.py --stages "${STAGE:-export_audio}" --set DEVICE='"cuda"' ${EXTRA_SET:-}
du -sh output/audio_train/latent_fcall_*traindev* 2>/dev/null || true
echo EXP7_EXPORT_OK
