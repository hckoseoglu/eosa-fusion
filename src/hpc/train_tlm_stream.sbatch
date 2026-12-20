#!/bin/bash
# GPU: train/tlm -- the STREAM-TRAINED T-LMs (src/train/tlm.py STREAM_TRAIN x STREAM_HORIZONS_MS): the cells' recipe on a real
# streaming recogniser's words of the train split, every word at the frame it arrived in; then the checkpoints packed to half
# precision and every training's loss log + the training-vs-dev loss figures.  ~25 min per model on an A40 (4 models per name).
#     sbatch src/hpc/train_tlm_stream.sbatch
#     EXTRA_SET="--set STREAM_NAMES=['timing_guard25']" sbatch src/hpc/train_tlm_stream.sbatch      (one name of STREAM_TRAIN only)
#     EXTRA_SET="--set SEED=1" sbatch --array=0-23%1 src/hpc/train_tlm_stream.sbatch      ONE model per array task (train + pack):
#         task i -> names[i // 4], STREAM_HORIZONS_MS[i % 4], names = STREAM_NAMES or every key of STREAM_TRAIN (src/train/tlm.py
#         settings; here the seed-1 replicates, in output/tlm_s1).  The loss figures are drawn once afterwards:
#         SCRIPT=src/train/tlm.py STAGES=loss_curves sbatch src/hpc/cpu_stage.sbatch
# Needs the streams of the train/dev split, output/asr/<engine><variant>/traindev/stream_{asr,timing}.json:
#     STAGES=transcribe,align,delays,streams EXTRA_SET="--set LOOP_GUARD=25 --set EVAL_SETS=['traindev']" sbatch src/hpc/exp8_transcribe.sbatch
# and data/vad/train_dev_user_turns.json (train_tlm_vad.sbatch).  The models are scored by exp8 afterwards, on the packed checkpoints:
#     STAGES=tlm,tables,noloop,figure EXTRA_SET="--set LOOP_GUARD=25 --set EVAL_SETS=['test984']" sbatch src/hpc/exp8_transcribe.sbatch
#   EXTRA_SET="--set ..." is appended to the command (e.g. --set SMOKE=True); STAGES picks the stages.
#SBATCH --job-name=train_tlm_stream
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
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then   # array task -> one (stream model, horizon) from the script's own settings
    read -r N H < <(python3 src/train/tlm.py --list ${EXTRA_SET:-} | python3 -c '
import ast, sys
s = dict(l.split(" = ", 1) for l in sys.stdin.read().splitlines() if " = " in l)
names = ast.literal_eval(s["STREAM_NAMES"]) or list(ast.literal_eval(s["STREAM_TRAIN"]))
H = ast.literal_eval(s["STREAM_HORIZONS_MS"])
i = int(sys.argv[1]); print(names[i // len(H)], H[i % len(H)])' "$SLURM_ARRAY_TASK_ID")
    echo "stream model: ${N}, horizon ${H} ms"
    # The task's own model is the LAST --set (a later --set wins).  No cells and no ablations in this run: pack then touches the
    # task's one checkpoint only, never a model another task is still training.
    python3 src/train/tlm.py --stages ${STAGES:-train_stream,pack} --set DEVICE='"cuda"' ${EXTRA_SET:-} --set "HORIZONS_MS=[]" --set "ABLATIONS={}" --set "STREAM_NAMES=['$N']" --set "STREAM_HORIZONS_MS=[$H]"
else
    python3 src/train/tlm.py --stages ${STAGES:-train_stream,pack,loss_curves} --set DEVICE='"cuda"' ${EXTRA_SET:-}
fi
echo TRAIN_TLM_STREAM_OK
