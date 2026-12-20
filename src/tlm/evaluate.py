"""EPA metrics for a T-LM checkpoint on a SpokenWOZ test set: stream -> one probability per decision frame ->
the audio pipeline's metric sweep (same aligned labels, thresholds, min_turn_length, collar as the audio run).

    python -m src.tlm.evaluate --ckpt output/tlm/h240/d240/best --delay_ms 240 --horizon_ms 240 \
        --data data/SpokenWOZ/text_5700_test/data.full.json --processed data/dump_full/spokenwoz/processed_test.json \
        --out output/tlm/h240/d240/test1000        # add --ids results/selected_50_dialogues.txt for the pinned 50

Writes <out>/epa_metrics_tlm_d<delay>_h<H>.{txt,json}, <out>/frame_probs.pt ({dialogue: float16 [T]}) and
<out>/summary.json (frame AUC over the scored decisions).  Frames with no decision (outside user turns, or
sub-token slots) stay 0; a frame with several decisions keeps the last one (the most informed).
--reuse_probs: when <out>/frame_probs.pt exists, skip the model and only re-sweep the stored probabilities (e.g.
after a change of the threshold grid); the table is rewritten, frame_probs.pt and summary.json are kept.  With --ids the
sweep covers those dialogues only; --tables_to D then writes the table to D, so the full table of <out> stays (exp8: the
dialogues without a recogniser loop).
--states_dir D: also write the backbone state behind every decision, <D>/<dialogue>.pt = {"state": float16 [T, 768],
"has_decision": bool [T]} on the same frame grid (the input of the fusion rungs F1 / F2, src/fusion/features.py);
~3 MB per dialogue, so exp7 keeps them only while a cell's heads train.
--stream F [--stream_clock own|delay]: score the model on a MEASURED word stream (a real recogniser, exp8) instead of the
dataset words at a constant delay: F = {"name", "streams", "context"} as in src.tlm.data.build_examples; turns, frames and
labels are unchanged, the table tag gets the suffix _<name><clock initial> (e.g. tlm_d480_asrd).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
from src.utils.data_utils import align_labels_with_frames  # noqa: E402
from src.common.metrics import MAPPING, sweep, write_table  # noqa: E402
from src.tlm.data import FREQ, TimingDataset, build_examples, load_json, make_collate, read_id_list, vad_from_processed  # noqa: E402
from src.tlm.model import load_checkpoint, pick_device  # noqa: E402


def aligned_for(segments):
    labels = [[s["turn"], s["start_time"], s["end_time"], s["text"]] for s in segments]
    start, end = labels[0][1], labels[-1][2]
    T = int(round((end - start) * FREQ))
    al, _ = align_labels_with_frames(labels, T, MAPPING)
    return np.array(al), start, T


def aligned_all(processed, keys):
    aligned, lengths = {}, {}
    for k in keys:
        al, start, T = aligned_for(processed[k]["ch0"]["segments"])
        assert abs(start) < 1e-6, f"{k}: dialogue grid does not start at 0 ({start})"
        aligned[k] = al; lengths[k] = T
    return aligned, lengths


class StateWriter:
    """Collects the backbone state at every decision frame of a dialogue (last decision in a frame wins, like the
    probabilities) and writes <dir>/<dialogue>.pt once all of the dialogue's turns went through the model, so at most a
    few dialogues are held in memory.  Dialogues without a scored turn get no file (the loader treats a missing file as
    "no decision anywhere")."""

    def __init__(self, out_dir, lengths, examples):
        self.dir, self.lengths = out_dir, lengths
        self.left = collections.Counter(e.dialogue for e in examples)
        self.buf = {}
        os.makedirs(out_dir, exist_ok=True)

    def add(self, dialogue, frames, h):
        """frames: decision frame per row of h ([n_decisions, D] float32, cpu)."""
        if dialogue not in self.buf:
            T = self.lengths[dialogue]
            self.buf[dialogue] = (torch.zeros(T, h.shape[1], dtype=torch.float16), torch.zeros(T, dtype=torch.bool))
        st, has = self.buf[dialogue]
        for t, v in zip(frames, h):
            if t < len(st):
                st[t] = v.to(torch.float16); has[t] = True
        self.left[dialogue] -= 1
        if self.left[dialogue] == 0:
            self.flush(dialogue)

    def flush(self, dialogue):
        st, has = self.buf.pop(dialogue)
        torch.save({"state": st, "has_decision": has}, os.path.join(self.dir, f"{dialogue}.pt"))

    def close(self):
        for d in list(self.buf):
            self.flush(d)


def run_model(model, ds, dl, lengths, device, states=None):
    """The model over a TimingDataset: {dialogue: per-frame probability [T]} on the frame grid (frames without a decision
    stay 0, the last decision in a frame wins), plus the flat decision-level (probabilities, labels) for the frame AUC.
    Also used by src.tlm.train to select checkpoints on the dev split's HEA.  `states`: an optional StateWriter."""
    frame_probs = {k: np.zeros(T, dtype=np.float32) for k, T in lengths.items()}
    p_all, y_all = [], []
    with torch.no_grad():
        for b in dl:
            out = model(b["input_ids"].to(device), b["stale"].to(device), b["attention_mask"].to(device), return_hidden=states is not None,
                        audio=b["audio"].to(device) if "audio" in b else None)
            logits, hidden = (out[0].float().cpu(), out[1].float().cpu()) if states is not None else (out.float().cpu(), None)
            for row, i in enumerate(b["idx"]):
                e = ds.examples[i]; item = ds.items[i]
                pos = item["label_mask"].nonzero().squeeze(-1)
                p = torch.sigmoid(logits[row, pos]).numpy(); y = item["labels"][pos].numpy()
                fp = frame_probs.get(e.dialogue)
                if fp is not None:
                    for t, pj in zip(item["frames"], p):
                        if t < len(fp):
                            fp[t] = pj                     # last decision in a frame wins
                if states is not None:
                    states.add(e.dialogue, item["frames"], hidden[row, pos])
                p_all.append(p); y_all.append(y)
    if states is not None:
        states.close()
    return frame_probs, (np.concatenate(p_all) if p_all else np.zeros(0)), (np.concatenate(y_all) if y_all else np.zeros(0))


def table_tag(cfg, delay):
    """tlm_d<D> for a constant-delay model; tlm_dmix_at<D> for the mixed-delay model evaluated at delay D; tlm_<model folder> for a
    model trained on a measured stream (src.tlm.train --stream: it has no delay); suffixes for the ablations and the early-fusion
    models (_<audio kind>L<block>)."""
    base = f"tlm_dmix_at{delay}" if cfg.get("delay_mix") else f"tlm_d{delay}"
    if cfg.get("stream"):
        base = "tlm_" + os.path.basename(os.path.normpath(cfg["out"]))
    return (base + ("_nowords" if cfg.get("no_words") else "") + ("_noctx" if cfg.get("context_turns", 6) == 0 else "")
            + ("_nostale" if cfg.get("no_staleness") else "")
            + (f"_{cfg['audio']}L{cfg.get('inject_block', 0)}" if cfg.get("audio", "none") != "none" else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--delay_ms", type=int, default=None, help="default: the checkpoint's training delay")
    ap.add_argument("--data", default=os.path.join(ROOT, "data/SpokenWOZ/text_5700_test/data.full.json"))
    ap.add_argument("--processed", default=os.path.join(ROOT, "data/dump/spokenwoz/processed_test.json"))
    ap.add_argument("--ids", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--horizon_ms", type=int, default=960)
    ap.add_argument("--min_turn_length", type=float, default=1.0)
    ap.add_argument("--collar", type=int, default=1)
    ap.add_argument("--reuse_probs", action="store_true", help="re-sweep <out>/frame_probs.pt instead of running the model")
    ap.add_argument("--tables_to", default=None, help="with --reuse_probs: folder for the re-swept table (default: <out>)")
    ap.add_argument("--states_dir", default=None, help="also write the 768-d state at every decision frame, one .pt per dialogue (fusion rungs F1 / F2)")
    ap.add_argument("--audio_dirs", nargs="*", default=[], help="an early-fusion checkpoint (config 'audio' = state | mimi): its audio files for this set")
    ap.add_argument("--stream", default=None, help="measured word stream (json of exp8) replacing the dataset words at a constant delay")
    ap.add_argument("--stream_clock", default="own", choices=["own", "delay"],
                    help="staleness clock of a --stream word: its own time, or (arrival - delay_ms)")
    args = ap.parse_args()

    probs_path = os.path.join(args.out, "frame_probs.pt")
    if args.reuse_probs and os.path.exists(probs_path):
        resweep(args, probs_path)
        return

    device = pick_device(args.device)
    model, tok, cfg = load_checkpoint(args.ckpt, device)
    from src.tlm.audio_input import make_source
    audio = make_source(cfg.get("audio", "none"), args.audio_dirs, device="cpu")
    if audio is not None:
        assert args.audio_dirs, f"checkpoint takes audio ({cfg['audio']}): give --audio_dirs"
    delay = cfg["delay_ms"] if args.delay_ms is None else args.delay_ms
    data = load_json(args.data); processed = json.load(open(args.processed))
    keys = read_id_list(args.ids) if args.ids else [k for k in processed if k in data]
    vad, skipped = vad_from_processed(processed, data, keys)
    keys = [k for k in keys if k in vad]
    stream = json.load(open(args.stream)) if args.stream else None
    ex = build_examples(data, vad, delay, cfg["context_turns"], min_turn_s=None, ids=keys, no_words=bool(cfg.get("no_words", False)),
                        h_frames=args.horizon_ms // 80,   # per-decision labels (frame AUC) at the evaluated horizon; the sweep below relabels anyway
                        stream=stream, stream_clock=args.stream_clock)
    ds = TimingDataset(ex, tok, cfg["max_len"], audio=audio, no_staleness=bool(cfg.get("no_staleness", False)))
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False, collate_fn=make_collate(tok.pad_token_id))
    print(f"tlm.evaluate: {len(keys)} dialogues ({len(skipped)} skipped for turn-count mismatch), {len(ex)} user turns, delay {delay} ms")

    aligned, lengths = aligned_all(processed, keys)
    states = StateWriter(args.states_dir, lengths, ex) if args.states_dir else None
    frame_probs, p_all, y_all = run_model(model, ds, dl, lengths, device, states)

    n_dlg, n_turns, rows = sweep(frame_probs, aligned, args.horizon_ms, FREQ, min_turn_length=args.min_turn_length, collar=args.collar)
    os.makedirs(args.out, exist_ok=True)
    tag = table_tag(cfg, delay) + (f"_{stream['name']}{args.stream_clock[0]}" if stream else "")
    write_table(os.path.join(args.out, f"epa_metrics_{tag}_h{args.horizon_ms}"), tag, n_dlg, n_turns, rows,
                extra={"ckpt": args.ckpt, "delay_ms": delay, "data": args.data, "skipped": skipped,
                       **({"stream": args.stream, "stream_clock": args.stream_clock} if stream else {})})
    torch.save({k: torch.from_numpy(v).to(torch.float16) for k, v in frame_probs.items()}, probs_path)
    from sklearn.metrics import roc_auc_score
    summary = {"ckpt": args.ckpt, "delay_ms": delay, "dialogues": n_dlg, "turns_scored": n_turns, "decisions": int(len(y_all)),
               "pos_frac": float(y_all.mean()), "frame_auc": float(roc_auc_score(y_all, p_all)) if 0 < y_all.sum() < len(y_all) else None,
               "skipped": skipped, **({"states_dir": args.states_dir} if states is not None else {}),
               "words_delivered_frac": float(np.mean([e.n_words_seen / e.n_words_total for e in ex if e.n_words_total])),   # mean share of a turn's words delivered before its last frame
               **({"stream": args.stream, "stream_clock": args.stream_clock} if stream else {})}
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    print(open(os.path.join(args.out, f"epa_metrics_{tag}_h{args.horizon_ms}.txt")).read())
    print(json.dumps({k: v for k, v in summary.items() if k != "skipped"}))


def resweep(args, probs_path):
    """The metric sweep over the probabilities a previous run stored (float16), without the model.  The table's tag
    comes from the checkpoint's config.json, or (checkpoint not on this machine) from the earlier table's json."""
    import glob
    cfg_path = os.path.join(args.ckpt, "config.json")
    earlier = sorted(glob.glob(os.path.join(args.out, f"epa_metrics_*_h{args.horizon_ms}.json")))
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        delay = cfg["delay_ms"] if args.delay_ms is None else args.delay_ms
        tag = table_tag(cfg, delay) + (f"_{json.load(open(args.stream))['name']}{args.stream_clock[0]}" if args.stream else "")
    elif earlier:
        prev = json.load(open(earlier[-1]))
        tag, delay = prev["tag"], (prev.get("delay_ms") if args.delay_ms is None else args.delay_ms)
    else:
        sys.exit(f"resweep: neither {cfg_path} nor an earlier table in {args.out} is available")
    stored = torch.load(probs_path)
    keys = [k for k in (read_id_list(args.ids) if args.ids else stored) if k in stored]
    processed = json.load(open(args.processed))
    aligned, lengths = aligned_all(processed, keys)
    frame_probs = {k: stored[k].float().numpy() for k in keys}
    for k in keys:
        assert len(frame_probs[k]) == lengths[k], f"{k}: stored {len(frame_probs[k])} frames, dialogue grid {lengths[k]}"
    summary_path = os.path.join(args.out, "summary.json")
    skipped = json.load(open(summary_path)).get("skipped", []) if os.path.exists(summary_path) else []
    print(f"tlm.evaluate: re-sweep of {probs_path} ({len(keys)} dialogues, stored float16 probabilities), delay {delay} ms, tag {tag}")
    n_dlg, n_turns, rows = sweep(frame_probs, aligned, args.horizon_ms, FREQ, min_turn_length=args.min_turn_length, collar=args.collar)
    to = args.tables_to or args.out
    os.makedirs(to, exist_ok=True)
    path = write_table(os.path.join(to, f"epa_metrics_{tag}_h{args.horizon_ms}"), tag, n_dlg, n_turns, rows,
                       extra={"ckpt": args.ckpt, "delay_ms": delay, "data": args.data, "skipped": skipped, "resweep": True,
                              **({"ids": args.ids} if args.ids else {}),
                              **({"stream": args.stream, "stream_clock": args.stream_clock} if args.stream else {})})
    print(open(path).read())


if __name__ == "__main__":
    main()
