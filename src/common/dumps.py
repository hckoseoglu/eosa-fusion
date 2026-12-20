"""Audio-dump helpers.  The authors' pipeline (run.py with `infer_params.dump_dir`) writes one file per dialogue,
`<dump dir>/<dialogue>.pt`, holding `probs` [T, 1] (sigmoid output per 80 ms frame), `aligned_labels` [T] (the
speaker/turn label of every frame, from which the metric derives the user turns), `latent` [T, 1024] (the pre-head
activation, only needed for experiments that are not in the report) and the start/end time.  A "slim" copy drops
the latent (3.7 GB -> 10 MB per 1,000 dialogues) and is what every table reads.
"""
import os

import torch


def load_dump(dump_dir, ids=None, head=0):
    """{dialogue: probs[T] (float32)}, {dialogue: aligned_labels[T]} for every dialogue in the directory (or in `ids`).
    `head` = the probability column (a multi-horizon model dumps one column per horizon head)."""
    keys = sorted(f[:-3] for f in os.listdir(dump_dir) if f.endswith(".pt") and (ids is None or f[:-3] in ids))
    probs, aligned = {}, {}
    for k in keys:
        a = torch.load(os.path.join(dump_dir, f"{k}.pt"), map_location="cpu", weights_only=False)
        probs[k] = a["probs"][:, head].float().numpy()
        aligned[k] = a["aligned_labels"].numpy()
    return probs, aligned


def slim_dump(src_dir, dst_dir, head=None):
    """Copy a dump directory without the latent; with `head`, keep only that probability column (so a multi-horizon
    dump becomes one [T, 1] dump per horizon, the format every table reads).  Returns the number of dialogues written."""
    os.makedirs(dst_dir, exist_ok=True)
    n = 0
    for f in sorted(os.listdir(src_dir)):
        if f.endswith(".pt"):
            a = torch.load(os.path.join(src_dir, f), map_location="cpu", weights_only=False)
            a.pop("latent", None)
            if head is not None:
                a["probs"] = a["probs"][:, head:head + 1].clone()
            torch.save(a, os.path.join(dst_dir, f))
            n += 1
    return n


def ensure_slim(slim_dir):
    """If `<name>_slim` is missing but `<name>` (the full dump) exists, create the slim copy.  Returns the usable dir
    or None when neither exists."""
    if os.path.isdir(slim_dir):
        return slim_dir
    full = slim_dir[:-5] if slim_dir.endswith("_slim") else None
    if full and os.path.isdir(full):
        print(f"{slim_dir} missing: slimming {full} ({slim_dump(full, slim_dir)} dialogues)")
        return slim_dir
    return None


if __name__ == "__main__":   # python -m src.common.dumps <src dir> <dst dir>
    import sys
    print(slim_dump(sys.argv[1], sys.argv[2]), "dialogues ->", sys.argv[2])
