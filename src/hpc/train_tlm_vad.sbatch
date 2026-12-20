#!/bin/bash
# CPU-only, one-off: the train/dev audio (10.3 GB download) and the VAD turn bounds of every train/dev user turn,
# which are the T-LM's training labels (src/train/tlm.py stage "vad").  Also frees the test-set resample copies (quota).
#                                                                     sbatch src/hpc/train_tlm_vad.sbatch
#   EXTRA_SET="--set SMOKE=True"  (or any --set overrides) is appended to the experiment command, e.g. for a smoke run.
#SBATCH --job-name=train_tlm_vad
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
rm -rf data/dump_full/spokenwoz/resampled_audios_test_target_sr_24000 data/dump_full/spokenwoz_separate_channels
rm -rf data/dump/spokenwoz/resampled_audios_test_target_sr_24000 data/dump/spokenwoz_separate_channels
python3 src/setup/prepare_spokenwoz.py --train-audio
python3 src/train/tlm.py --stages vad --set VAD_WORKERS=8 ${EXTRA_SET:-}
echo TRAIN_TLM_VAD_OK
