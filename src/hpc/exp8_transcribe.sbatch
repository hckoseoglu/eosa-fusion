#!/bin/bash
# GPU: exp8 transcribe -- Kyutai's streaming recogniser (kyutai/stt-1b-en_fr-candle, downloaded from Hugging Face into
# $HF_HOME on the first run, 2.4 GB) over the user channel of the test dialogues; one text token per 80 ms frame ->
# output/asr/kyutai_stt1b/<set>/{tokens/, words.json, meta.json}.  ~100x real time at BATCH=32 on an A40.
#     sbatch src/hpc/exp8_transcribe.sbatch                                              (the pinned 50, a few minutes)
#     EXTRA_SET="--set EVAL_SETS=['test984']" sbatch src/hpc/exp8_transcribe.sbatch       (the 984 test dialogues)
#   EXTRA_SET="--set ..." is appended to the experiment command.  The later stages (align ... tables) run on a laptop
#   after `rsync output/asr/kyutai_stt1b/<set>/{words.json,meta.json}` (or on the cluster with STAGES=...).
#   The train/dev split for the stream-trained T-LM (4,700 dialogues, ~2 h; then src/hpc/train_tlm_stream.sbatch):
#     STAGES=transcribe,align,delays,streams EXTRA_SET="--set LOOP_GUARD=25 --set EVAL_SETS=['traindev']" sbatch --time=08:00:00 src/hpc/exp8_transcribe.sbatch
#SBATCH --job-name=exp8_transcribe
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=04:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 src/experiments/exp8_streaming_asr.py --stages "${STAGES:-transcribe}" --set DEVICE='"cuda"' --set BATCH=32 ${EXTRA_SET:-}
du -sh output/asr/* 2>/dev/null || true
echo EXP8_TRANSCRIBE_OK
