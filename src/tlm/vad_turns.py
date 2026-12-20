"""Acoustic (VAD) bounds for every USER turn of a SpokenWOZ data.json, read straight from the stereo wav.

Replicates the audio pipeline's label clock without its disk-heavy steps (no channel-split or resampled
copies):  src/data/data_processing._process_single_item_vad  (silero VAD at the native 8 kHz over the ASR
segment [first BeginTime, last EndTime] of the user channel = channel 0, min_silence 0, min_speech 0,
neg_threshold 0.9) followed by the same overlap patching the pipeline applies when it builds
processed_<mode>.json (times rounded to 4 dp; zero-length -> +1 ms; a user turn that starts before the
previous user turn ends shortens that previous turn, or drops it if nothing is left).

Output json: {dialogue: [{"turn_idx", "asr_start_s", "asr_end_s", "vad_start_s", "vad_end_s", "dropped"}]}
turn_idx indexes dlg["log"]; the list covers every user turn in order.  `vad_*` are the label bounds.

    python -m src.tlm.vad_turns --data data/SpokenWOZ/text_5700_train_dev/data.json \
        --audio_dir data/SpokenWOZ/audio_5700_train_dev --out data/vad/train_dev_user_turns.json --workers 8
    # sanity against the pipeline (the 50 local dialogues):
    python -m src.tlm.vad_turns --data data/SpokenWOZ/text_5700_test/data.json --audio_dir data/SpokenWOZ/audio_5700_test \
        --ids results/selected_50_dialogues.txt --out /tmp/x.json --verify data/dump/spokenwoz/processed_test.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time

_MP = multiprocessing.get_context("spawn")      # fork after torch init deadlocks on Linux (see progress.md)
_vad = None
SR = 8000


def _init():
    global _vad
    import torch
    torch.set_num_threads(1)
    from silero_vad import load_silero_vad
    _vad = load_silero_vad()


def _one(args):
    """(key, wav_path, [(turn_idx, asr_start_s, asr_end_s), ...]) -> (key, [dict, ...])"""
    key, wav, turns = args
    import numpy as np
    import soundfile as sf
    from silero_vad import get_speech_timestamps
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    assert sr == SR, f"{key}: expected {SR} Hz, got {sr}"
    y = y[:, 0]                                      # channel 0 = user (spokenwoz_dataset.handle_channels order)
    out = []
    for ti, s, e in turns:
        seg = y[round(s * SR):round(e * SR)]
        vad = get_speech_timestamps(seg, _vad, return_seconds=False, sampling_rate=SR,
                                    min_silence_duration_ms=0, min_speech_duration_ms=0, neg_threshold=0.9)
        if not vad:
            vb, ve = 0.0, e - s
        else:
            vb, ve = vad[0]["start"] / SR, vad[-1]["end"] / SR
        out.append({"turn_idx": ti, "asr_start_s": s, "asr_end_s": e,
                    "vad_start_s": round(s + vb, 4), "vad_end_s": round(s + ve, 4), "dropped": False})
    # the pipeline's patching (data_processing.py, processed_<mode>.json, user channel)
    kept: list[dict] = []
    for t in out:
        if t["vad_end_s"] <= t["vad_start_s"]:
            t["vad_end_s"] = t["vad_start_s"] + 0.001
        if kept and t["vad_start_s"] < kept[-1]["vad_end_s"]:
            if t["vad_start_s"] <= kept[-1]["vad_start_s"]:
                kept[-1]["dropped"] = True
                kept.pop()
            else:
                kept[-1]["vad_end_s"] = t["vad_start_s"]
        kept.append(t)
    return key, out


def user_turn_segments(dlg: dict) -> list[tuple[int, float, float]]:
    """Same segment definition as preprocess_spokenwoz: words[0].BeginTime .. words[-1].EndTime."""
    segs = []
    for i, t in enumerate(dlg["log"]):
        if t.get("tag") == "user" and t.get("words"):
            segs.append((i, t["words"][0]["BeginTime"] / 1000.0, t["words"][-1]["EndTime"] / 1000.0))
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--audio_dir", required=True)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify", default=None, help="processed_<mode>.json to compare user segments against")
    args = ap.parse_args()

    data = json.load(open(args.data))
    keys = [l.strip() for l in open(args.ids) if l.strip()] if args.ids else list(data)
    jobs = []
    for k in keys:
        wav = os.path.join(args.audio_dir, k + ".wav")
        if k not in data or not os.path.exists(wav):
            print(f"[skip] {k}: missing json or wav"); continue
        jobs.append((k, wav, user_turn_segments(data[k])))
    t0 = time.time(); res = {}
    with _MP.Pool(args.workers, initializer=_init) as pool:
        for i, (k, out) in enumerate(pool.imap_unordered(_one, jobs, chunksize=4)):
            res[k] = out
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} dialogues, {round(time.time() - t0)} s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, "w"))
    n_t = sum(len(v) for v in res.values()); n_d = sum(t["dropped"] for v in res.values() for t in v)
    print(f"vad_turns: {len(res)} dialogues, {n_t} user turns ({n_d} dropped by overlap patching), {round(time.time() - t0)} s -> {args.out}")

    if args.verify:
        proc = json.load(open(args.verify)); worst = 0.0; n_cmp = 0; mism = 0
        for k, turns in res.items():
            if k not in proc:
                continue
            segs = [s for s in proc[k]["ch0"]["segments"] if s["turn"] == "user"]
            mine = [t for t in turns if not t["dropped"]]
            if len(segs) != len(mine):
                mism += 1; print(f"[verify] {k}: {len(segs)} pipeline user segments vs {len(mine)} here"); continue
            for s, t in zip(segs, mine):
                worst = max(worst, abs(s["start_time"] - t["vad_start_s"]), abs(s["end_time"] - t["vad_end_s"])); n_cmp += 1
        print(f"verify vs {args.verify}: {n_cmp} turns compared, {mism} dialogues with count mismatch, max |diff| = {worst:.4f} s")


if __name__ == "__main__":
    main()
