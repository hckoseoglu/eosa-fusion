# Shared environment for the Slurm jobs in src/hpc/ (BOUN CMPE HPC, enroot container ghcr.io#bouncmpe/cuda-python3).
#
# Every job is a thin wrapper: it sets up the container and runs ONE experiment script from src/experiments/ with
# the same settings a laptop run would use (only DEVICE / the delay list differ, passed with --set).  Nothing runs on
# the cluster that is not in this repository.
#
# Submit every job FROM THE REPOSITORY ROOT:   sbatch src/hpc/<job>.sbatch
# (the jobs resolve the repo as $SLURM_SUBMIT_DIR; every path in the repo is relative to it).
#
# Cluster facts (Oct 2026): /users (home) is mounted noexec, so no venv can live there; the container rootfs is
# writable, so the python deps are installed into the image's own venv at job start, from wheel files kept in
# $HOME/wheels (downloaded once by prep_env.sbatch) -> no network needed at job start, ~1 min.
export HOME=/users/$(id -un)
export REPO=${SLURM_SUBMIT_DIR:-$PWD}
export WHEELS=$HOME/wheels
export HF_HOME=$HOME/.cache/huggingface          # model weights / datasets are data files: fine under noexec
export PIP_CACHE_DIR=$HOME/.cache/pip
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
export WANDB_MODE=disabled
export NO_TORCH_COMPILE=1   # moshi wraps rope/gating in torch.compile on CUDA; dynamo failed in the container -> eager
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$WHEELS" "$REPO/output"
if [ -f /opt/python3/venv/base/bin/activate ]; then
    source /opt/python3/venv/base/bin/activate            # inside the container: its own venv
    MODE=container
else
    # No container (src/hpc/host.sbatch; 11 Nov 2026: pyxis could not start containers after /tmp had been emptied and
    # /tmp/enroot-data recreated by one user's job with mode 700): a Python 3.8 venv on /dev/shm, the only writable mount that allows execution,
    # built from $HOME/wheels-cp38 (cp38 wheels downloaded on the login node).  Only the T-LM jobs run this way: the audio
    # model needs moshi, which needs Python >= 3.10.
    export WHEELS=$HOME/wheels-cp38
    HOSTVENV=/dev/shm/venv-$(id -un)
    ( flock 9; [ -f "$HOSTVENV/bin/activate" ] || python3 -m venv "$HOSTVENV"; ) 9>"$HOSTVENV.lock"   # concurrent jobs share one venv
    source "$HOSTVENV/bin/activate"
    MODE=host
fi
cd "$REPO"

# moshi 0.2.13 is installed with --no-deps: we only import moshi.modules.transformer (no aiohttp/sounddevice),
# and its aiohttp pin conflicts with the resolver.  Everything else resolves normally from the wheel dir.
# transformers is pinned below 5: 5.x requires torch >= 2.6 and the wheel dir holds both (5 Nov 2026: a job picked 5.20.2
# and MimiModel refused to load); huggingface_hub < 1 goes with transformers 4.x.
PKGS="torch==2.4.1 torchaudio==2.4.1 transformers>=4.46,<5 huggingface_hub<1 scikit-learn easydict numpy<2 einops sphn safetensors sentencepiece librosa coloredlogs matplotlib PyYAML tqdm wandb silero-vad soundfile"

install_deps() {   # from local wheels only (prep_env.sbatch must have run once)
    if [ "$MODE" = host ]; then   # one install per venv, serialised: four jobs installing at once corrupted pip's metadata (11 Nov 2026)
        ( flock 9; [ -f "$HOSTVENV/.deps-ok" ] || { python3 -m pip install -q --no-index --find-links "$WHEELS" $PKGS 2>&1 | tail -2 && touch "$HOSTVENV/.deps-ok"; }; ) 9>"$HOSTVENV.lock"
    else
        python3 -m pip install -q --no-index --find-links "$WHEELS" $PKGS 2>&1 | tail -2
    fi
    if [ "$MODE" = container ]; then
        python3 -m pip install -q --no-index --find-links "$WHEELS" --no-deps "moshi==0.2.13" 2>&1 | tail -2
        echo "deps: $(python3 -c 'import torch, torchaudio, transformers, moshi, silero_vad, soundfile, librosa; print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "torchaudio", torchaudio.__version__, "transformers", transformers.__version__, "moshi", moshi.__version__)')"
    else
        echo "deps (host mode, no moshi): $(python3 -c 'import torch, transformers, sklearn; print("python", __import__("sys").version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available(), "transformers", transformers.__version__)')"
    fi
}
install_sherpa() {   # the second recogniser's runtime (exp8, ENGINE=nemo_fc*; src/hpc/exp8_asr_cpu.sbatch): two wheels, 17 MB,
    # downloaded into the wheel folder on the first call.  Kept out of PKGS: no other job needs it, and a missing wheel there
    # would stop every job at install_deps
    ls "$WHEELS"/sherpa_onnx-2.0.4-*.whl >/dev/null 2>&1 || python3 -m pip download -q -d "$WHEELS" "sherpa-onnx==2.0.4" 2>&1 | tail -1
    python3 -m pip install -q --no-index --find-links "$WHEELS" "sherpa-onnx==2.0.4" 2>&1 | tail -2
    echo "sherpa-onnx $(python3 -c 'import sherpa_onnx; print(sherpa_onnx.__version__)')"
}
echo "host=$(hostname) user=$(id -un) repo=$REPO mode=$MODE python=$(python3 --version 2>&1) gpus=${CUDA_VISIBLE_DEVICES:-none}"
