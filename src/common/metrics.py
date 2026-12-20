"""EPA metric sweep (MRA / PAR / ERC / HEA) for per-frame probabilities -- the same code path
the audio trainer uses (src.utils.fc_metrics.evaluate_latency_parallel) with the same aggregation.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
from easydict import EasyDict  # noqa: E402
from src.utils.fc_metrics import evaluate_latency_parallel  # noqa: E402

SPECIAL = {"system_end": "<system_end>", "user_end": "<user_end>", "system": "system", "user": "user"}
MAPPING = {tok: i for i, tok in enumerate(SPECIAL.values())}
USER_ID = MAPPING["user"]


# Threshold grid of every sweep: the paper's 40 points on [0.05, 0.7] plus 0.01-0.04 below them (added 4 Nov 2026) and
# 0.75-0.95 above them (7 Nov 2026).  A well-calibrated short-horizon model (h <= 320 ms: probabilities rarely above
# 0.05 outside its label window) could otherwise not be driven to the ERC budgets the matched-ERC tables compare at
# (ERC 18 at thr 0.05 for h = 240), and a long-horizon head of the matched audio model (h >= 1280: probabilities above
# 0.7 for most of the turn) could not be driven down to ERC 10.  Each segment is (first, last, n_points) for
# torch.linspace; the authors' metric code takes one segment, so the sweep runs once per segment and concatenates the
# rows.  The 40 paper points are unchanged, so older tables are a subset.  12 Nov 2026: a third floor segment 0.001-0.009 (every
# fusion head saturates below 0.01 at h = 240 ms, so ERC 20-25 was unreachable there); tables written before that date were
# swept without it (their txt lists the thresholds).
THR = ((0.001, 0.009, 9), (0.01, 0.04, 4), (0.05, 0.7, 40), (0.75, 0.95, 5))


def _segments(thr):
    """thr = one (first, last, n) segment or a tuple of them."""
    return (tuple(thr),) if isinstance(thr[0], (int, float)) else tuple(tuple(s) for s in thr)


def make_cfg(horizon_ms=960, freq=12.5, thr=(0.05, 0.7, 40), min_turn_length=1.0, collar=1):
    return EasyDict({
        "infer_params": {"threshold_range": list(thr), "min_turn_length": min_turn_length,
                         "infer_accuracy_collar_frames": collar},
        "data": {"label_params": {"forecast_intervals_ms": [horizon_ms]}, "audio_params": {"freq": freq}},
    })


def sweep(frame_probs: dict, aligned: dict, horizon_ms=960, freq=12.5, thr=THR, min_turn_length=1.0, collar=1,
          per_turn=False):
    """frame_probs / aligned: {key: 1-D array}; thr = one linspace segment or several (default THR).
    Returns (n_dialogues, n_turns, rows), the rows of all segments in order; with per_turn=True a fourth value: the
    per-turn outcomes behind every row ({"thr": [T], "dialogue": [N], "fc": [T, N] realized anticipation in frames,
    "cut": [T, N] premature fire, "prop": [T, N] redundant-computation share, "h_frames", "collar", "freq"}), the
    input of bootstrap_matched (confidence intervals over dialogues)."""
    n_dlg = n_turns = 0
    rows, parts = [], []
    for seg in _segments(thr):
        n_dlg, n_turns, seg_rows, seg_turns = _sweep_segment(frame_probs, aligned, horizon_ms, freq, seg, min_turn_length, collar)
        rows += seg_rows
        parts.append(seg_turns)
    if not per_turn:
        return n_dlg, n_turns, rows
    pt = {"thr": np.concatenate([t["thr"] for t in parts]), "dialogue": parts[0]["dialogue"],
          "fc": np.concatenate([t["fc"] for t in parts], axis=0), "cut": np.concatenate([t["cut"] for t in parts], axis=0),
          "prop": np.concatenate([t["prop"] for t in parts], axis=0),
          "h_frames": horizon_ms * freq / 1000.0, "collar": collar, "freq": freq}
    return n_dlg, n_turns, rows, pt


def _sweep_segment(frame_probs: dict, aligned: dict, horizon_ms, freq, thr, min_turn_length, collar):
    cfg = make_cfg(horizon_ms, freq, thr, min_turn_length, collar)
    thresholds = torch.linspace(thr[0], thr[1], thr[2])
    h_frames = horizon_ms * freq / 1000.0
    per = {i: {"fc": [], "cut": [], "prop": []} for i in range(len(thresholds))}
    dlg = []
    n_turns = 0
    for k, p in frame_probs.items():
        p = torch.as_tensor(np.asarray(p, dtype=np.float32))[None, :, None]
        al = torch.as_tensor(np.asarray(aligned[k]))
        res = evaluate_latency_parallel(cfg, p, al, USER_ID, 0, None, al)
        for item in res:
            n_turns += 1
            dlg.append(k)
            for i in range(len(thresholds)):
                per[i]["fc"].append(item["interval_forecast"][i].numpy())
                per[i]["cut"].append(item["first_non_interval_binary"][i].numpy())
                per[i]["prop"].append(item["proportion_of_total_early_cutoffs"][i].numpy())
    rows = []
    FC = np.zeros((len(thresholds), n_turns), dtype=np.float32)
    CUT = np.zeros((len(thresholds), n_turns), dtype=np.uint8)
    PROP = np.zeros((len(thresholds), n_turns), dtype=np.float32)
    for i, t in enumerate(thresholds):
        fc = np.array(per[i]["fc"]).reshape(-1)
        cut = np.array(per[i]["cut"]).reshape(-1)
        prop = np.array(per[i]["prop"]).reshape(-1)
        FC[i], CUT[i], PROP[i] = fc, cut, prop
        rows.append({"thr": round(float(t), 4),
                     "MRA_ms": float(np.round(np.median(np.round(fc / freq, 4)) * 1000)),
                     "PAR": round(float(np.mean(cut) * 100), 1),
                     "ERC": round(float(np.mean(prop) * 100), 1),
                     "HEA": round(float(np.mean(fc >= (h_frames - collar)) * 100), 1)})
    return len(frame_probs), n_turns, rows, {"thr": thresholds.numpy(), "dialogue": np.array(dlg), "fc": FC, "cut": CUT, "prop": PROP}


PER_TURN_DIR = "output/per_turn"   # per-turn outcomes are a few MB per table: kept outside results/, mirrored path


def save_per_turn(table_prefix: str, pt: dict) -> str:
    """Store the per-turn outcomes of a table under PER_TURN_DIR/<table path>.npz; returns the path."""
    path = os.path.join(PER_TURN_DIR, table_prefix.lstrip("./") + ".npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **pt)
    return path


def load_per_turn(table_prefix: str) -> dict:
    d = np.load(os.path.join(PER_TURN_DIR, table_prefix.lstrip("./") + ".npz"), allow_pickle=False)
    return {k: d[k] for k in d.files}


def bootstrap_matched(pt: dict, targets=(25, 20, 10), n_boot=1000, seed=0) -> dict:
    """Confidence interval of HEA at matched ERC by resampling DIALOGUES (not turns): for every resample the
    ERC-closest threshold is re-picked and HEA recomputed, so the interval also covers the choice of the operating
    point.  Returns {target: {"hea": point estimate, "erc": point ERC, "lo": 2.5 %, "hi": 97.5 %, "sd": std}}."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(pt["dialogue"], return_inverse=True)
    n_dlg, n_thr = len(uniq), pt["fc"].shape[0]
    hit = (pt["fc"] >= (float(pt["h_frames"]) - float(pt["collar"]))).astype(np.float64)
    prop = pt["prop"].astype(np.float64)
    hit_d = np.stack([np.bincount(inv, weights=hit[i], minlength=n_dlg) for i in range(n_thr)])    # [T, D] hits per dialogue
    prop_d = np.stack([np.bincount(inv, weights=prop[i], minlength=n_dlg) for i in range(n_thr)])  # [T, D]
    n_d = np.bincount(inv, minlength=n_dlg).astype(np.float64)                                      # turns per dialogue
    counts = np.stack([np.bincount(rng.integers(0, n_dlg, n_dlg), minlength=n_dlg) for _ in range(n_boot)]).astype(np.float64)
    n = counts @ n_d                                                                                # [B]
    erc_b = (counts @ prop_d.T) / n[:, None] * 100.0                                                # [B, T]
    hea_b = (counts @ hit_d.T) / n[:, None] * 100.0
    erc_0 = prop_d.sum(axis=1) / n_d.sum() * 100.0
    hea_0 = hit_d.sum(axis=1) / n_d.sum() * 100.0
    out = {}
    for tgt in targets:
        i0 = int(np.argmin(np.abs(erc_0 - float(tgt))))
        ib = np.argmin(np.abs(erc_b - float(tgt)), axis=1)
        heas = np.array(hea_b[np.arange(n_boot), ib], dtype=np.float64)
        lo, hi = np.percentile(heas, [2.5, 97.5])
        out[int(tgt)] = {"hea": round(float(hea_0[i0]), 1), "erc": round(float(erc_0[i0]), 1),
                         "lo": round(float(lo), 1), "hi": round(float(hi), 1), "sd": round(float(heas.std()), 2)}
    return out


def write_table(path_prefix: str, tag: str, n_dlg: int, n_turns: int, rows: list, extra: dict | None = None):
    import json
    with open(path_prefix + ".json", "w") as f:
        json.dump({"tag": tag, "dialogues": n_dlg, "turns_scored": n_turns, **(extra or {}), "rows": rows}, f, indent=2)
    with open(path_prefix + ".txt", "w") as f:
        f.write(f"# {tag}  dialogues={n_dlg} turns={n_turns} " + " ".join(f"{k}={v}" for k, v in (extra or {}).items()) + "\n")
        f.write("   thr  MRA(ms)   PAR%   ERC%   HEA%\n")
        for r in rows:
            f.write(f"{r['thr']:6.3f} {r['MRA_ms']:8.0f} {r['PAR']:6.1f} {r['ERC']:6.1f} {r['HEA']:6.1f}\n")
    return path_prefix + ".txt"


def matched_rows(rows: list, targets=(30, 25, 20, 15, 10, 5)):
    """The sweep row whose ERC is closest to each target ("HEA at matched ERC")."""
    return {t: min(rows, key=lambda r: abs(r["ERC"] - t)) for t in targets}


def hea_at_erc(rows: list, target: float) -> float:
    """HEA at exactly `target` ERC, linear between the two sweep rows that bracket it (nan outside the sweep's ERC range).
    For comparisons of a few points: neighbouring rows lie 2-3 ERC apart at short horizons, so the closest row (matched_rows)
    can sit 1 ERC to either side of the target, which is 2-3 HEA."""
    import numpy as np
    best = {}
    for r in rows:
        best[r["ERC"]] = max(r["HEA"], best.get(r["ERC"], -1.0))
    x = sorted(best)
    return float(np.interp(target, x, [best[v] for v in x])) if x and x[0] <= target <= x[-1] else float("nan")


def read_table(path: str) -> list:
    """Rows of a table written by write_table (.txt or .json)."""
    import json
    import re
    if path.endswith(".json"):
        return json.load(open(path))["rows"]
    rows = []
    for line in open(path):
        m = re.match(r"\s*(0\.\d+|1\.000)\s+(-?\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
        if m:
            rows.append({"thr": float(m[1]), "MRA_ms": float(m[2]), "PAR": float(m[3]), "ERC": float(m[4]), "HEA": float(m[5])})
    return rows


TARGETS = (30, 25, 20, 15, 10, 5)


def matched_header(width: int = 45, targets=TARGETS) -> str:
    return f"{'system':{width}s} | " + " | ".join(f"ERC~{t:2d}: thr  MRA   PAR   HEA (ERC)" for t in targets)


def matched_line(name: str, rows: list, width: int = 45, targets=TARGETS) -> str:
    """One table line: per ERC target, the matched row as `thr MRA PAR HEA (ERC)`."""
    m = matched_rows(rows, targets)
    return f"{name:{width}s} | " + " | ".join(
        f"       {m[t]['thr']:.3f} {m[t]['MRA_ms']:4.0f} {m[t]['PAR']:5.1f} {m[t]['HEA']:5.1f} ({m[t]['ERC']:4.1f})" for t in targets)
