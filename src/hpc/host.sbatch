#!/bin/bash
# GPU, NO container: runs one src/hpc wrapper on the host Python (a 3.8 venv on /dev/shm built from $HOME/wheels-cp38, see
# common.sh) when pyxis cannot start containers (11 Nov 2026: /tmp was emptied and /tmp/enroot-data recreated by one user's job with mode 700).  The
# wrapper's own #SBATCH lines are ignored (it is run with bash); resources come from this file.  T-LM jobs only (train_tlm_*,
# exp7_train, exp7_heads): the audio model needs moshi, which needs Python >= 3.10.
#     JOB=src/hpc/exp7_train.sbatch STAGE=early sbatch --array=0-7%4 src/hpc/host.sbatch
#     JOB=src/hpc/exp7_train.sbatch STAGE=controls CELL=0 sbatch src/hpc/host.sbatch
#SBATCH --job-name=host
#SBATCH --gpus=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=48G
#SBATCH --time=16:00:00
#SBATCH --output=output/slurm-%x-%j.out
set -euo pipefail
: "${JOB:?set JOB=<wrapper under src/hpc/>}"
echo "host mode: running $JOB without the container"
exec bash "$JOB"
