"""Fusion rungs F1 (representation MLP) and F2 (fusion transformer over a causal window) on top of the frozen audio EPA
model and the frozen T-LM (exp7; docs/notes/fusion_depth_plan.md section 4).  The backbones are never run here: every
input comes from src.fusion.features (their logits and states per 80 ms frame).

  F1  [LN(audio state, 1024) ; LN(text state, 768)] -> Linear(width) -> GELU -> Dropout -> [ . ; audio logit ; text logit ] -> Linear(1)
      (F1 contains F0: the two logits enter the last layer)
  F2  the last K frames of both state sequences -> Linear(width) each, + stream embedding + position embedding -> one sequence
      of 2K tokens -> `layers` pre-norm transformer layers -> head over [output at the current audio token ; output at the
      current text token ; the two logits] -> Linear(1)

Training: BCE over the frames of user turns >= min_turn_frames (EPA's loss mask, src.common.labels.frame_labels), AdamW,
model selection / early stopping on the dev set by the reported metric (mean HEA at the matched ERC targets; the frame-AUC
selected model is kept as the control, since a head can raise the frame AUC without moving the low-ERC operating point --
the F0 result of 8 Nov 2026).  A data set is a list of dialogue ids: dialogues are loaded a few at a time, so the full
train split (~30 GB of states) never sits in memory.  Scoring: a probability for every frame of each test dialogue -> the
metric sweep of src.common.metrics with the per-turn outcomes kept (bootstrap confidence intervals over dialogues).

    python -m src.fusion.heads --rung F1 --out output/smoke/f1 ...   (one rung; the experiment script drives the grid)
"""
from __future__ import annotations

import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.labels import frame_labels
from src.common.metrics import bootstrap_matched, matched_rows, save_per_turn, sweep, write_table
from src.fusion.features import CellSources, windows

D_AUDIO, D_TEXT = 1024, 768


class F1(nn.Module):
    """init_from_f0 = (w_audio, w_tlm, w_product, bias) of a fitted F0: the head then starts EXACTLY as that F0 (hidden path
    zero-initialised, the product a*t added as a third logit input) and can only move away from it if the data pushes it --
    the "cannot lose to F0 at initialisation" control."""

    def __init__(self, width=256, dropout=0.1, d_audio=D_AUDIO, d_text=D_TEXT, init_from_f0=None):
        super().__init__()
        self.ln_a, self.ln_t = nn.LayerNorm(d_audio), nn.LayerNorm(d_text)
        self.hidden = nn.Linear(d_audio + d_text, width)
        self.drop = nn.Dropout(dropout)
        self.with_product = init_from_f0 is not None
        self.out = nn.Linear(width + (3 if self.with_product else 2), 1)
        if init_from_f0 is not None:
            w_a, w_t, w_at, b = init_from_f0
            with torch.no_grad():
                self.out.weight.zero_(); self.out.bias.fill_(float(b))
                self.out.weight[0, width], self.out.weight[0, width + 1], self.out.weight[0, width + 2] = float(w_a), float(w_t), float(w_at)

    def forward(self, a_state, t_state, a_logit, t_logit):   # [B, 1024], [B, 768], [B], [B] -> logits [B]
        h = self.drop(F.gelu(self.hidden(torch.cat([self.ln_a(a_state), self.ln_t(t_state)], -1))))
        extra = [a_logit[:, None], t_logit[:, None]] + ([(a_logit * t_logit)[:, None]] if self.with_product else [])
        return self.out(torch.cat([h] + extra, -1)).squeeze(-1)


class F2(nn.Module):
    def __init__(self, K=25, width=256, layers=2, heads=4, dropout=0.1, d_audio=D_AUDIO, d_text=D_TEXT):
        super().__init__()
        self.K = K
        self.proj_a, self.proj_t = nn.Linear(d_audio, width), nn.Linear(d_text, width)
        self.stream, self.pos = nn.Embedding(2, width), nn.Embedding(K, width)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(2 * width + 2, 1)

    def forward(self, a_win, t_win, a_logit, t_logit):   # [B, K, 1024], [B, K, 768] (frame t-K+1 .. t), [B], [B]
        K = a_win.shape[1]
        pos = self.pos(torch.arange(K, device=a_win.device))[None]
        xa = self.proj_a(a_win) + pos + self.stream.weight[0]
        xt = self.proj_t(t_win) + pos + self.stream.weight[1]
        z = self.norm(self.encoder(torch.cat([xa, xt], 1)))                     # [B, 2K, width]
        cur = torch.cat([z[:, K - 1], z[:, 2 * K - 1], a_logit[:, None], t_logit[:, None]], -1)
        return self.out(cur).squeeze(-1)


def make(rung, K=25, width=256, layers=2, dropout=0.1, init_from_f0=None):
    return F1(width, dropout, init_from_f0=init_from_f0) if rung == "F1" else F2(K, width, layers, 4, dropout)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def inputs(d, model, idx, device):
    """The model inputs of frames `idx` (LongTensor) of a loaded dialogue: states (fp16, on device) and logits."""
    if isinstance(model, F2):
        a = windows(d["a_state"], model.K)[idx]; t = windows(d["t_state"], model.K)[idx]
    else:
        a = d["a_state"][idx]; t = d["t_state"][idx]
    return (a.to(device), t.to(device), torch.from_numpy(d["a_logit"])[idx].to(device), torch.from_numpy(d["t_logit"])[idx].to(device))


def forward(model, a, t, a_l, t_l):
    return model(a.float(), t.float(), a_l, t_l)


def predict_frames(model, d, device, idx=None, chunk=512) -> np.ndarray:
    """Probabilities of frames `idx` (default: every frame) of one loaded dialogue."""
    idx = torch.arange(len(d["aligned"])) if idx is None else idx
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), chunk):
            out.append(torch.sigmoid(forward(model, *inputs(d, model, idx[i:i + chunk], device))).float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, dtype=np.float32)


def dev_scores(model, src: CellSources, ids, h_frames, min_turn_frames, device, targets=(25, 15, 10)):
    """Both selection criteria on the dev dialogues from one pass: the frame AUC over the loss-mask frames and the mean
    HEA at the matched ERC targets (the reported metric, through the same sweep as the test tables)."""
    from sklearn.metrics import roc_auc_score
    model.eval()
    probs, aligned = predict(model, src, ids, device)
    P, Y = [], []
    for k, p in probs.items():
        y, m = frame_labels(aligned[k], h_frames, min_turn_frames)
        if m.any():
            P.append(p[m]); Y.append(y[m])
    P, Y = np.concatenate(P), np.concatenate(Y)
    auc = float(roc_auc_score(Y, P)) if 0 < Y.sum() < len(Y) else float("nan")
    Pc = np.clip(P.astype(np.float64), 1e-7, 1 - 1e-7)
    loss = float(-np.mean(Y * np.log(Pc) + (1 - Y) * np.log(1 - Pc)))   # the training objective (BCE on the loss-mask frames) on dev
    _, _, rows = sweep(probs, aligned, horizon_ms=h_frames * 80)
    m = matched_rows(rows, targets)
    hea = {t: m[t]["HEA"] for t in targets}
    return {"auc": auc, "loss": loss, "hea": float(np.mean(list(hea.values()))), "hea_at": hea}


def train(rung, src: CellSources, train_ids, dev_ids, h_frames, min_turn_frames=25, seed=0, epochs=10, patience=2, lr=1e-3,
          weight_decay=0.01, batch_frames=1024, dialogues_per_step=8, K=25, width=256, layers=2, dropout=0.1, device="cpu",
          select="hea", targets=(25, 15, 10), log=print, init_from_f0=None):
    """Fit one rung.  Model selection and early stopping on the dev set by `select`: "hea" = mean HEA at the matched ERC
    targets (the reported metric; default) or "auc" = frame AUC.  Returns (model with the selected weights, info dict with
    the history, alt) where alt is the model the OTHER criterion would have selected (the selection-criterion control;
    the same object as model when both criteria agree)."""
    torch.manual_seed(seed); np.random.seed(seed); rng = random.Random(seed)
    device = torch.device(device)
    model = make(rung, K, width, layers, dropout, init_from_f0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    other = "auc" if select == "hea" else "hea"
    best = {c: (-1.0, None, 0) for c in ("hea", "auc")}   # criterion -> (score, state, epoch)
    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        ids = list(train_ids); rng.shuffle(ids)
        tot = n = 0
        for i in range(0, len(ids), dialogues_per_step):
            parts = []
            for k in ids[i:i + dialogues_per_step]:
                d = src.load(k)
                y, m = frame_labels(d["aligned"], h_frames, min_turn_frames)
                if m.any():
                    parts.append(inputs(d, model, torch.from_numpy(np.flatnonzero(m)), device) + (torch.from_numpy(y[m]).to(device),))
            if not parts:
                continue
            a, t, a_l, t_l, y = (torch.cat(x) for x in zip(*parts))
            perm = torch.randperm(len(y), device=device)
            for j in range(0, len(y), batch_frames):
                b = perm[j:j + batch_frames]
                loss = F.binary_cross_entropy_with_logits(forward(model, a[b], t[b], a_l[b], t_l[b]), y[b])
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(b); n += len(b)
        dev = dev_scores(model, src, dev_ids, h_frames, min_turn_frames, device, targets)
        history.append({"epoch": epoch, "train_loss": round(tot / max(n, 1), 4), "dev_loss": round(dev["loss"], 4), "dev_auc": round(dev["auc"], 4),
                        "dev_hea": round(dev["hea"], 2), "dev_hea_at": dev["hea_at"], "minutes": round((time.time() - t0) / 60, 1)})
        log(f"  {rung} seed {seed} epoch {epoch}: train loss {tot / max(n, 1):.4f}  dev loss {dev['loss']:.4f}  dev frame AUC {dev['auc']:.4f}  dev HEA@ERC {dev['hea']:.2f} "
            f"{dev['hea_at']}  ({(time.time() - t0) / 60:.1f} min)")
        for c in ("hea", "auc"):
            if dev[c] > best[c][0]:
                best[c] = (dev[c], copy.deepcopy(model.state_dict()), epoch)
        if epoch - best[select][2] >= patience:
            break
    model.load_state_dict(best[select][1]); model.eval()
    if best[other][2] == best[select][2]:
        alt = model
    else:
        alt = make(rung, K, width, layers, dropout, init_from_f0).to(device); alt.load_state_dict(best[other][1]); alt.eval()
    info = {"rung": rung, "seed": seed, "params": n_params(model), "select": select, "best_epoch": best[select][2],
            "best_dev": round(best[select][0], 4), "alt_select": other, "alt_epoch": best[other][2], "alt_dev": round(best[other][0], 4),
            "best_dev_auc": round(best["auc"][0], 4), "epochs_run": len(history), "history": history,
            "config": {"h_frames": h_frames, "min_turn_frames": min_turn_frames, "epochs": epochs, "patience": patience, "lr": lr,
                       "weight_decay": weight_decay, "batch_frames": batch_frames, "dialogues_per_step": dialogues_per_step,
                       "K": K, "width": width, "layers": layers, "dropout": dropout, "targets": list(targets),
                       "init_from_f0": list(map(float, init_from_f0)) if init_from_f0 is not None else None}}
    return model, info, alt


def predict(model, src: CellSources, ids, device):
    """{dialogue: probabilities [T]} and {dialogue: aligned labels [T]} for the sweep."""
    probs, aligned = {}, {}
    for k in ids:
        d = src.load(k)
        probs[k] = predict_frames(model, d, device).astype(np.float32); aligned[k] = d["aligned"]
    return probs, aligned


def score(probs, aligned, horizon_ms, table_prefix, tag, extra=None, targets=(25, 20, 10), min_turn_length=1.0):
    """Sweep + table + per-turn outcomes + bootstrap CI of HEA at the matched ERC targets; returns the summary dict."""
    n, nt, rows, pt = sweep(probs, aligned, horizon_ms=horizon_ms, min_turn_length=min_turn_length, per_turn=True)
    write_table(table_prefix, tag, n, nt, rows, extra=extra)
    save_per_turn(table_prefix, pt)
    m = matched_rows(rows, targets)
    ci = bootstrap_matched(pt, targets)
    return {"dialogues": n, "turns": nt, **{str(t): m[t] for t in targets}, "ci": {str(t): ci[t] for t in targets}}


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rung", choices=["F1", "F2"], required=True)
    ap.add_argument("--audio_dirs", nargs="+", required=True, help="audio dumps (probs + latent, or + --latent_dirs)")
    ap.add_argument("--audio_head", type=int, default=0)
    ap.add_argument("--latent_dirs", nargs="*", default=[])
    ap.add_argument("--tlm_probs", nargs="+", required=True, help="frame_probs.pt / merged_frame_probs.pt files (merged)")
    ap.add_argument("--state_dirs", nargs="+", required=True)
    ap.add_argument("--train_ids", required=True); ap.add_argument("--dev_ids", required=True); ap.add_argument("--test_ids", required=True)
    ap.add_argument("--horizon_ms", type=int, default=960)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from src.common.paths import read_ids
    tlm = {}
    for p in a.tlm_probs:
        tlm.update(torch.load(p, map_location="cpu"))
    src = CellSources(a.audio_dirs, a.audio_head, tlm, a.state_dirs, a.latent_dirs)
    ids = {s: src.available(read_ids(getattr(a, f"{s}_ids"))) for s in ("train", "dev", "test")}
    print({s: len(v) for s, v in ids.items()}, "dialogues")
    model, info, _ = train(a.rung, src, ids["train"], ids["dev"], a.horizon_ms // 80, seed=a.seed, epochs=a.epochs, device=a.device)
    os.makedirs(a.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.out, f"{a.rung.lower()}_s{a.seed}.pt"))
    probs, aligned = predict(model, src, ids["test"], a.device)
    tag = f"{a.rung.lower()}_s{a.seed}"
    s = score(probs, aligned, a.horizon_ms, os.path.join(a.out, f"epa_metrics_{tag}_h{a.horizon_ms}"), tag, extra={"params": info["params"]})
    json.dump({**info, "test": s}, open(os.path.join(a.out, f"{tag}.json"), "w"), indent=2)
    print(json.dumps({k: s[k] for k in ("25", "20", "10", "ci")}, indent=None))


if __name__ == "__main__":
    main()
