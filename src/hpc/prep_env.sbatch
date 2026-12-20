#!/bin/bash
# One-off, CPU-only: (1) download the wheel files into $HOME/wheels and install them into the container venv,
# (2) cache gpt2 and kyutai/mimi, (3) download + lay out SpokenWOZ (test audio, test + train/dev text; the train/dev
# audio comes with train_tlm_vad.sbatch), (4) create the EPA checkpoint run folders, (5) a 1-dialogue CPU smoke of exp1.
# Re-run only if deps change.                                                        sbatch src/hpc/prep_env.sbatch
#SBATCH --job-name=prep_env
#SBATCH --container-image ghcr.io\#bouncmpe/cuda-python3
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/src/hpc/common.sh"

echo "=== (1) wheels  $(date)"
python3 -m pip download -q -d "$WHEELS" "torch==2.4.1" "torchaudio==2.4.1" --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -1
python3 -m pip download -q -d "$WHEELS" --no-deps "moshi==0.2.13" 2>&1 | tail -1
python3 -m pip download -q -d "$WHEELS" "transformers>=4.46,<5" scikit-learn easydict "numpy<2" einops sphn safetensors sentencepiece huggingface_hub librosa coloredlogs matplotlib PyYAML tqdm wandb silero-vad soundfile 2>&1 | tail -1
echo "wheels: $(ls $WHEELS | wc -l) files, $(du -sh $WHEELS | cut -f1)"
install_deps

echo "=== (2) model caches  $(date)"
python3 -c "from transformers import AutoModel, AutoTokenizer; AutoTokenizer.from_pretrained('gpt2'); AutoModel.from_pretrained('gpt2'); print('gpt2 cached')"
python3 -c "from transformers import MimiModel, AutoFeatureExtractor; MimiModel.from_pretrained('kyutai/mimi'); AutoFeatureExtractor.from_pretrained('kyutai/mimi'); print('mimi cached')"

echo "=== (3) SpokenWOZ  $(date)"
python3 src/setup/prepare_spokenwoz.py

echo "=== (4) + (5) EPA checkpoint run folders and a 1-dialogue CPU smoke of exp1  $(date)"
python3 src/experiments/exp1_audio_epa.py --stages checkpoint --set SETS='["test50","test"]'
python3 src/experiments/exp1_audio_epa.py --stages infer --set SETS='["test50"]' --set LIMIT=1 --set DEVICE='"cpu"'
echo PREP_OK
