"""Fetch the EPA audio checkpoint (viks66/endpoint-anticipation, h = 960 ms) and create the run folder run.py expects.

    python src/setup/setup_epa_checkpoint.py --name epa_h960_test50 --data_config configs/epa/data_test50.yaml
    python src/setup/setup_epa_checkpoint.py --name epa_h960_test   --data_config configs/epa/data_test.yaml

Creates data/ckpt/<name>/best_val_acc.pt (link into the huggingface cache; --copy for a real copy) and
data/ckpt/<name>/train_config.yaml = the authors' config.yaml with `data_config` pointing at the given data config
(the only field that differs; the authors' file points at their cluster).  run.py --infer <name> then reads both.
The checkpoint's sha256 is printed so it can be compared across machines (4c1a51e3... on 26 Oct 2026).
"""
import argparse
import hashlib
import os
import shutil

import yaml
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HF_REPO = "viks66/endpoint-anticipation"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run folder name under data/ckpt/ (= the --infer name for run.py)")
    ap.add_argument("--data_config", required=True, help="data config (relative to the repo root) this run should use")
    ap.add_argument("--copy", action="store_true", help="copy the 100 MB checkpoint instead of linking the cached file")
    ap.add_argument("--repo", default=HF_REPO, help="Hugging Face repo id of the checkpoint, or a local directory holding best_val_acc.pt + config.yaml")
    args = ap.parse_args()
    assert os.path.exists(os.path.join(ROOT, args.data_config)), f"missing {args.data_config}"

    if os.path.isdir(args.repo):
        ckpt, cfg_path = os.path.join(args.repo, "best_val_acc.pt"), os.path.join(args.repo, "config.yaml")
    else:
        ckpt = hf_hub_download(args.repo, "best_val_acc.pt")
        cfg_path = hf_hub_download(args.repo, "config.yaml")
    out = os.path.join(ROOT, "data", "ckpt", args.name)
    os.makedirs(out, exist_ok=True)

    dst = os.path.join(out, "best_val_acc.pt")
    if os.path.lexists(dst):
        os.remove(dst)
    (shutil.copyfile if args.copy else os.symlink)(os.path.abspath(ckpt), dst)

    cfg = yaml.safe_load(open(cfg_path))
    cfg["data_config"] = args.data_config
    with open(os.path.join(out, "train_config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"data/ckpt/{args.name}/: best_val_acc.pt ({'copy' if args.copy else 'link'}), train_config.yaml -> {args.data_config}")
    print("checkpoint sha256:", sha256(ckpt))
    print(f"horizon: {cfg['data']['label_params']['forecast_intervals_ms']} ms, context {cfg['model_params']['context']} frames")


if __name__ == "__main__":
    main()
