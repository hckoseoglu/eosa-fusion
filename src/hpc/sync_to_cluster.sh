#!/bin/bash
# Push the repository's code to the cluster (run from a VPN-connected machine; host alias `boun-hpc` in ~/.ssh/config).
# Only code, configs and the small id lists / tables go over; data, checkpoints and dumps are (re)built on the
# cluster by the jobs in src/hpc/.  Results come back with:   rsync -az boun-hpc:$R/results/ results/
#
# Job order for a full reproduction:  prep_env -> exp1_audio_epa -> train_tlm_vad -> exp5_audio_traindev ->
# train_tlm_cells (--array over the 70 (horizon, delay) cells) + train_tlm_ablation (x10) -> exp5_heads -> train_audio_codes -> train_audio (x2) -> train_audio_infer;
# exp0 / exp3 / exp4 and the table / figure stages run anywhere.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=${CLUSTER_HOST:-boun-hpc}; R=${CLUSTER_REPO:-~/eosa-fusion/anticipation-model}
ssh $H "mkdir -p $R/output $R/results"
rsync -az --exclude __pycache__ README.md run.py infer.py requirements.txt src configs $H:$R/
rsync -az --exclude __pycache__ --exclude '*.png' --exclude 'cells' results/ $H:$R/results/
echo "synced to $H:$R"
