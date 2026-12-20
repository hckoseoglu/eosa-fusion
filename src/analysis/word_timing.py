"""What SpokenWOZ's word timestamps are, measured on the user turns of the test set.

The transcripts come from Alibaba Cloud's offline recording-file recognition; the segment (turn) boundaries are the
recogniser's own endpointer, the word times inside a segment are interpolated.  Measured:
  1. the ASR segment vs the VAD-refined turn bounds of the audio pipeline (padding before / after the speech),
  2. how contiguous adjacent words are (gap between a word's EndTime and the next BeginTime),
  3. whether word durations are integer multiples of a per-turn unit, and how the number of units depends on the
     word's letter count,
  4. the gap distribution (what a "pause inside a turn" looks like in this data).
Experiment: src/experiments/exp0_dataset_stats.py."""
import collections
import json

import numpy as np

from src.tlm.data import turn_words, vad_from_processed


def _pct(x):
    return f"{100 * float(np.mean(x)):.1f}%"


def word_timing_stats(data_json: str, processed_json: str, out_path: str) -> str:
    """data_json = the test transcripts; processed_json = the audio pipeline's VAD-processed test set."""
    data = json.load(open(data_json))
    processed = json.load(open(processed_json))
    vad, skipped = vad_from_processed(processed, data)
    L = ["# SpokenWOZ word timestamps vs acoustics, user turns of the test set (src/experiments/exp0_dataset_stats.py)", ""]

    # 1. ASR segment bounds vs VAD bounds
    start_off, end_off = [], []
    for k, turns in vad.items():
        for t in turns:
            w = data[k]["log"][t["turn_idx"]]["words"]
            start_off.append(w[0]["BeginTime"] / 1000 - t["vad_start_s"]); end_off.append(w[-1]["EndTime"] / 1000 - t["vad_end_s"])
    so, eo = np.array(start_off), np.array(end_off)
    L += [f"1. ASR segment vs VAD-refined turn ({len(so)} user turns in {len(vad)} dialogues; {len(skipped)} dialogues skipped for turn-count mismatch)",
          f"   first BeginTime - VAD start: median {np.median(so):+.3f} s (p5 {np.percentile(so, 5):+.3f}, p95 {np.percentile(so, 95):+.3f}); negative (ASR starts earlier) in {_pct(so < 0)} of turns",
          f"   last EndTime  - VAD end:    median {np.median(eo):+.3f} s (p5 {np.percentile(eo, 5):+.3f}, p95 {np.percentile(eo, 95):+.3f}); positive (ASR ends later)  in {_pct(eo > 0)} of turns", ""]

    # 2-4. inside the turn
    gaps, turn_all_multiples, units_by_len, units, contiguous_turns, n_turns = [], [], collections.defaultdict(list), [], 0, 0
    for k, v in data.items():
        for t in v["log"]:
            if t["tag"] != "user" or not turn_words(t):
                continue
            w = t["words"]; n_turns += 1
            g = [w[i + 1]["BeginTime"] - w[i]["EndTime"] for i in range(len(w) - 1)]
            gaps += g
            if not all(x == 0 for x in g) or len(w) < 2:
                continue                                  # 3. is measured on single-segment (fully contiguous) turns
            contiguous_turns += 1
            d = [x["EndTime"] - x["BeginTime"] for x in w]
            unit = min(d)
            # the times are rounded to ms, so a 307.67 ms unit shows up as 307 / 308 / 615 / 923: allow 10 % of a unit
            ok = unit > 0 and all(abs(x / unit - round(x / unit)) < 0.1 for x in d)
            turn_all_multiples.append(ok)
            if ok:
                units.append(unit)
                for x, word in zip(d, w):
                    units_by_len[len(word["Word"].strip())].append(round(x / unit))
    gaps = np.array(gaps)
    L += [f"2. Adjacent words inside a user turn ({n_turns} turns, {len(gaps)} word pairs)",
          f"   gap == 0 (contiguous): {_pct(gaps == 0)} of pairs; turns (>= 2 words) with every pair contiguous: {contiguous_turns}",
          f"   gap > 80 ms: {_pct(gaps > 80)}, > 320 ms: {_pct(gaps > 320)}, > 640 ms: {_pct(gaps > 640)}", "",
          f"3. Word durations in the {contiguous_turns} fully contiguous turns, as multiples of the turn's shortest word (the unit)",
          f"   every word's duration is an integer multiple of the unit (within 10 %): {_pct(turn_all_multiples)} of these turns",
          f"   unit: median {np.median(units):.0f} ms, p10 {np.percentile(units, 10):.0f}, p90 {np.percentile(units, 90):.0f} ms",
          "   units per word by letter count (median [p10-p90], n):"]
    for n in sorted(units_by_len):
        u = np.array(units_by_len[n])
        if len(u) >= 50:
            L.append(f"     {n:2d} letters: {np.median(u):.0f} [{np.percentile(u, 10):.0f}-{np.percentile(u, 90):.0f}]  n={len(u)}")
    pos = gaps[gaps > 0]
    L += ["", f"4. Positive gaps ({len(pos)} pairs, {_pct(gaps > 0)} of all pairs): median {np.median(pos):.0f} ms, "
          f"p25 {np.percentile(pos, 25):.0f}, p75 {np.percentile(pos, 75):.0f}, p95 {np.percentile(pos, 95):.0f} ms",
          "   => pauses inside a turn are almost never visible in the word times; a run of word-free frames in the text stream",
          "      is (nearly always) the end of an ASR segment, not a hesitation."]
    text = "\n".join(L) + "\n"
    open(out_path, "w").write(text)
    return text
