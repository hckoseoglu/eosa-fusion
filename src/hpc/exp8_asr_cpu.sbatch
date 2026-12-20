#!/bin/bash
# CPU: exp8 with the SECOND recogniser (ENGINE = nemo_fc<L>: NVIDIA's cache-aware streaming FastConformer, transducer decoder,
# look-ahead L ms, run by sherpa-onnx), the stages that need no GPU: transcribe (one stream per core) -> align -> delays -> streams.
#     sbatch src/hpc/exp8_asr_cpu.sbatch                                                        (480 ms, the pinned 50)
#     LOOKAHEAD="80 480 1040" sbatch src/hpc/exp8_asr_cpu.sbatch                                (the pilot: one after the other)
#     EXTRA_SET="--set EVAL_SETS=['test984','traindev']" sbatch --time=24:00:00 src/hpc/exp8_asr_cpu.sbatch
#     LOOKAHEAD=80 EXTRA_SET="--set EVAL_SETS=['test984','traindev']" sbatch --time=14:30:00 --cpus-per-task=16 --mem=24G src/hpc/exp8_asr_cpu.sbatch
#   (the 80 ms model is the slow one: 1.2-1.5x real time per core against 4.5x at 480 ms, 251 h of audio; a stream needs ~0.6 G)
#   EXTRA_SET="--set ..." is appended to the experiment command; STAGES picks the stages; sbatch --cpus-per-task=N changes the
#   number of streams that run at once.  The first run downloads the runtime (two wheels, 17 MB, into $HOME/wheels) and the
#   model (450 MB per look-ahead, into data/asr_models/, sha256 checked: src/setup/setup_streaming_asr.py).
#   The T-LM stages of the same engine need a GPU:
#     STAGES=tlm,tables,noloop,figure EXTRA_SET="--set ENGINE='nemo_fc480' --set EVAL_SETS=['test984']" sbatch src/hpc/exp8_transcribe.sbatch
#SBATCH --job-name=exp8_asr_cpu
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"
install_deps
install_sherpa
for L in ${LOOKAHEAD:-480}; do
    python3 src/setup/setup_streaming_asr.py --lookahead "$L"
    python3 src/experiments/exp8_streaming_asr.py --stages "${STAGES:-transcribe,align,delays,streams}" --set ENGINE="'nemo_fc$L'" \
        --set WORKERS="${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_SET:-}
done
du -sh output/asr/* data/asr_models 2>/dev/null || true
echo EXP8_ASR_CPU_OK
