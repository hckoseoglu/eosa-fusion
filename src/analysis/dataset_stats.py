"""SpokenWOZ statistics for the report's dataset section (train / dev / test / pinned 50): dialogues, turns, words and
durations per turn (from the ASR word timestamps), dialogue lengths, user -> system gaps, domains, and the wav format
and total audio of the test set.  Experiment: src/experiments/exp0_dataset_stats.py."""
from __future__ import annotations
import ast
import collections
import glob
import json
import os
import statistics as st

import soundfile as sf


def _med(x):
    return st.median(x) if x else 0


def _mean(x):
    return sum(x) / len(x) if x else 0


def _p90(x):
    return sorted(x)[int(0.9 * len(x))] if x else 0


def split_stats(dialogues: dict, name: str) -> list[str]:
    n_turns = collections.Counter(); words = collections.defaultdict(list); dur = collections.defaultdict(list)
    dlg_dur, turns_per_dlg, gaps, domains, n_dom = [], [], [], collections.Counter(), []
    overlaps = transitions = empty = 0
    for v in dialogues.values():
        log = v["log"]; turns_per_dlg.append(len(log))
        try:
            g = ast.literal_eval(v["goal"]) if isinstance(v["goal"], str) else v["goal"]
            ds = [x for x, y in g.items() if isinstance(y, dict) and y and x not in ("message", "topic")]
        except Exception:
            ds = []
        domains.update(ds); n_dom.append(len(ds))
        last_end = prev_tag = None; ends = []
        for t in log:
            tag = t["tag"]; n_turns[tag] += 1
            w = t.get("words") or []
            if not w:
                empty += 1; continue
            words[tag].append(len(w))
            b, e = w[0]["BeginTime"], w[-1]["EndTime"]; dur[tag].append((e - b) / 1000)
            if prev_tag == "user" and tag == "system" and last_end is not None:
                transitions += 1; gap = (b - last_end) / 1000; gaps.append(gap); overlaps += gap < 0
            prev_tag = tag; last_end = e; ends.append(e)
        if ends:
            dlg_dur.append(max(ends) / 1000)
    L = [f"== {name}: {len(dialogues)} dialogues",
         f"  turns total {sum(turns_per_dlg)} {dict(n_turns)}, turns without words {empty}",
         f"  turns/dialogue mean {_mean(turns_per_dlg):.1f} median {_med(turns_per_dlg):.0f} min {min(turns_per_dlg)} max {max(turns_per_dlg)}"]
    for tag in ("user", "system"):
        L.append(f"  {tag}: words/turn mean {_mean(words[tag]):.1f} median {_med(words[tag]):.0f} | duration s (ASR word times) "
                 f"mean {_mean(dur[tag]):.2f} median {_med(dur[tag]):.2f} p90 {_p90(dur[tag]):.2f} | total words {sum(words[tag])}")
    L.append(f"  user turns < 1 s: {sum(x < 1 for x in dur['user'])} ({100 * _mean([x < 1 for x in dur['user']]):.1f}%), "
             f"< 2 s: {sum(x < 2 for x in dur['user'])}")
    L.append(f"  dialogue duration (last word end) mean {_mean(dlg_dur):.1f} s median {_med(dlg_dur):.1f} min {min(dlg_dur):.1f} "
             f"max {max(dlg_dur):.1f}, total {sum(dlg_dur) / 3600:.1f} h")
    L.append(f"  user -> system gap: n {transitions} median {_med(gaps):.3f} s mean {_mean(gaps):.3f} s, "
             f"overlap (< 0) {overlaps} ({100 * overlaps / max(transitions, 1):.1f}%)")
    L.append(f"  domains {domains.most_common()}; domains/dialogue mean {_mean(n_dom):.2f}; single-domain {sum(x == 1 for x in n_dom)}")
    L.append(f"  id prefixes {dict(collections.Counter(k[:3] for k in dialogues))}")
    return L


def spokenwoz_stats(full_dir: str, pinned_ids: list[str], out_path: str) -> str:
    """full_dir = data/SpokenWOZ_full.  Writes the report and returns it."""
    train_dev = json.load(open(os.path.join(full_dir, "text_5700_train_dev", "data.json")))
    val = set(open(os.path.join(full_dir, "text_5700_train_dev", "valListFile.json")).read().split())   # one id per line
    test = json.load(open(os.path.join(full_dir, "text_5700_test", "data.json")))
    L = ["# SpokenWOZ statistics (src/experiments/exp0_dataset_stats.py). Turn durations are from the ASR word timestamps",
         "# (first BeginTime to last EndTime), not the VAD-refined bounds used as labels.", ""]
    L += split_stats({k: v for k, v in train_dev.items() if k not in val}, "train (train_dev minus valListFile)")
    L += split_stats({k: v for k, v in train_dev.items() if k in val}, "dev (valListFile)")
    L += split_stats(test, "test (full)")
    L += split_stats({k: test[k] for k in pinned_ids}, "test, pinned 50")
    wavs = sorted(glob.glob(os.path.join(full_dir, "audio_5700_test", "*.wav")))
    ds, fmts = [], collections.Counter()
    for f in wavs:
        i = sf.info(f); ds.append(i.frames / i.samplerate); fmts[(i.channels, i.samplerate, i.subtype)] += 1
    L += ["", f"== test audio: {len(wavs)} wavs, (channels, rate, sample format): {dict(fmts)}, total {sum(ds) / 3600:.2f} h, "
          f"mean {_mean(ds):.1f} s median {_med(ds):.1f} min {min(ds):.1f} max {max(ds):.1f}, "
          f"size {sum(os.path.getsize(f) for f in wavs) / 1e9:.2f} GB"]
    text = "\n".join(L) + "\n"
    open(out_path, "w").write(text)
    return text
