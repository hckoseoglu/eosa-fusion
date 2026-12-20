"""Late fusion of the audio EPA model and the T-LM: a logistic-regression head over
[audio logit, T-LM logit, audio logit * T-LM logit] per 80 ms frame (3 weights + bias).  Both base models are frozen.

Inputs: the audio dumps (frozen EPA model, no delay) and the T-LM frame probabilities of the model trained at the
same ASR delay (src.tlm.evaluate's frame_probs.pt, test + train/dev merged).  Labels and turn masks come from the
audio dump's aligned_labels (last h/80 frames of each user turn; training on turns >= 2 s).  The head is trained on
the train ids, its frame AUC reported on the val ids, and the sweep run on the test ids; "audio only" and "T-LM only"
are re-scored through the same sweep from the same inputs (sanity: they must reproduce their own tables).
Experiment: src/experiments/exp5_fusion.py.

    python -m src.fusion.head --delay_ms 240 --tlm_probs output/tlm/d240/merged_frame_probs.pt \
        --audio_dirs output/audio_dump/full_slim output/audio_dump/traindev_slim \
        --train_ids results/fusion/train_ids.txt --val_ids results/fusion/dev_ids.txt \
        --test_ids results/selected_50_dialogues.txt --out output/fusion/h960_pinned50/d240
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from src.common.labels import frame_labels
from src.common.metrics import bootstrap_matched, matched_rows, save_per_turn, sweep, write_table
from src.common.paths import read_ids

EPS = 1e-4


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load(keys, audio_dirs, tlm_probs):
    out = {}
    for k in keys:
        ap = next((os.path.join(d, f"{k}.pt") for d in audio_dirs if os.path.exists(os.path.join(d, f"{k}.pt"))), None)
        if ap is None or k not in tlm_probs:
            continue
        a = torch.load(ap, map_location="cpu", weights_only=False)
        al = a["aligned_labels"].numpy(); pa = a["probs"][:, 0].numpy().astype(np.float64)
        pt = tlm_probs[k].float().numpy().astype(np.float64)
        T = min(len(al), len(pa), len(pt))
        out[k] = {"aligned": al[:T], "a": logit(pa[:T]), "t": logit(pt[:T])}
    return out


def feats(a, t):
    return np.stack([a, t, a * t], 1)


def fit_and_score(delay_ms, tlm_probs_path, audio_dirs, train_ids, val_ids, test_ids, out,
                  horizon_ms=960, min_turn_frames=25, min_turn_length=1.0, C=1e4, quiet=False, targets=(25, 20, 10)):
    """Fit the head on train_ids, report val AUC, sweep fusion / audio-only / T-LM-only on test_ids.  Writes
    <out>/epa_metrics_f0tlm_d<D>_<system>[_h<H>][_min<MT>]_h<H>.{txt,json} and <out>/summary.json (matched rows + the bootstrap CI
    of HEA over dialogues, from the per-turn outcomes stored under output/per_turn/<out>/...); returns the summary."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    h_frames = horizon_ms // 80
    ids = {"train": read_ids(train_ids), "val": read_ids(val_ids), "test": read_ids(test_ids)}
    tlm = torch.load(tlm_probs_path, map_location="cpu")
    data = {s: load(ids[s], audio_dirs, tlm) for s in ids}
    if not quiet:
        print(f"delay {delay_ms} h {horizon_ms}: loaded train {len(data['train'])} val {len(data['val'])} test {len(data['test'])} dialogues")
    assert data["train"] and data["test"], "no train or test dialogues found in the audio dumps / T-LM probs"

    def xy(split):
        X, Y = [], []
        for k, d in data[split].items():
            y, m = frame_labels(d["aligned"], h_frames, min_turn_frames)
            X.append(feats(d["a"], d["t"])[m]); Y.append(y[m])
        return np.concatenate(X), np.concatenate(Y)
    Xtr, Ytr = xy("train"); Xva, Yva = xy("val")
    clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, Ytr)
    w = dict(zip(["audio_logit", "tlm_logit", "audio*tlm"], clf.coef_[0].round(4).tolist())); w["bias"] = round(float(clf.intercept_[0]), 4)
    aucs = {"val_fusion": roc_auc_score(Yva, clf.decision_function(Xva)), "val_audio": roc_auc_score(Yva, Xva[:, 0]), "val_tlm": roc_auc_score(Yva, Xva[:, 1])}
    if not quiet:
        print("head weights:", w, "| val frame AUC:", {k: round(v, 4) for k, v in aucs.items()}, f"| train frames {len(Ytr)} pos {Ytr.mean():.3f}")

    os.makedirs(out, exist_ok=True)
    systems = (("fusion", lambda d: 1 / (1 + np.exp(-clf.decision_function(feats(d["a"], d["t"]))))),
               ("audio_only", lambda d: 1 / (1 + np.exp(-d["a"]))),
               ("tlm_only", lambda d: 1 / (1 + np.exp(-d["t"]))))
    summary = {"delay_ms": delay_ms, "horizon_ms": horizon_ms, "min_turn_length": min_turn_length, "weights": w, "val_auc": aucs,
               "n_train_frames": int(len(Ytr)), "n_test_dialogues": len(data["test"])}
    for name, fn in systems:
        probs = {k: fn(d).astype(np.float32) for k, d in data["test"].items()}
        aligned = {k: d["aligned"] for k, d in data["test"].items()}
        if name == "fusion":   # the fused probabilities (float16, ~4 MB per cell): a later change of the threshold grid is a re-sweep, not a refit
            torch.save({k: torch.from_numpy(p).to(torch.float16) for k, p in probs.items()}, os.path.join(out, f"probs_{cell_tag(delay_ms, name, horizon_ms, min_turn_length)}.pt"))
        n, nt, rows, pt = sweep(probs, aligned, horizon_ms=horizon_ms, min_turn_length=min_turn_length, per_turn=True)
        tag = cell_tag(delay_ms, name, horizon_ms, min_turn_length)
        prefix = os.path.join(out, f"epa_metrics_{tag}_h{horizon_ms}")
        write_table(prefix, tag, n, nt, rows, extra={"weights": w, "val_auc": aucs, "min_turn_length": min_turn_length})
        save_per_turn(prefix, pt)   # per-turn outcomes -> bootstrap CI over dialogues (output/per_turn/...)
        m = matched_rows(rows, targets)
        ci = bootstrap_matched(pt, targets)
        summary[name] = {str(t): m[t] for t in targets}
        summary[name]["ci"] = {str(t): ci[t] for t in targets}
        summary["dialogues"], summary["turns"] = n, nt
        if not quiet:
            print(f"# {tag}: dialogues={n} turns={nt} | " + " | ".join(f"ERC~{t}: HEA {m[t]['HEA']} ({m[t]['ERC']}) PAR {m[t]['PAR']}" for t in targets))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    return summary


def cell_tag(delay_ms, name, horizon_ms=960, min_turn_length=1.0):
    """File tag of one (delay, system, horizon, filter) cell; the h = 960 / 1 s defaults carry no suffix."""
    return f"f0tlm_d{delay_ms}_{name}" + (f"_h{horizon_ms}" if horizon_ms != 960 else "") + (f"_min{min_turn_length:g}" if min_turn_length != 1.0 else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delay_ms", type=int, required=True)
    ap.add_argument("--tlm_probs", required=True)
    ap.add_argument("--audio_dirs", nargs="+", required=True)
    ap.add_argument("--train_ids", required=True)
    ap.add_argument("--val_ids", required=True)
    ap.add_argument("--test_ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon_ms", type=int, default=960, help="label window and metric horizon (h_frames = horizon_ms/80)")
    ap.add_argument("--min_turn_frames", type=int, default=25, help="training mask: turns shorter than this are not used (EPA: 2 s)")
    ap.add_argument("--min_turn_length", type=float, default=1.0, help="metric filter in seconds (repo default 1.0; paper: h/1000)")
    a = ap.parse_args()
    fit_and_score(a.delay_ms, a.tlm_probs, a.audio_dirs, a.train_ids, a.val_ids, a.test_ids, a.out, a.horizon_ms, a.min_turn_frames, a.min_turn_length)


if __name__ == "__main__":
    main()
