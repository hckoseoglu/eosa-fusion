"""Audio EPA vs fixed timer vs T-LM (d = 0) at h = 240 / 480 / 960 ms, HEA at matched ERC 25 / 20 / 10.

Same turns for all three systems: the test dialogues that have an audio dump (984 of 1,000), repo metric filter (1 s),
same aligned labels (src.tlm.evaluate.aligned_for on processed_test.json).  Audio EPA and T-LM were both trained for
h = 960 only; at 240 / 480 only the label window and the metric change (diagnostic, no retraining).
Fixed timer: reproduction/timers/timer.py, with tau swept in 80 ms steps (one frame).

    .venv/bin/python reproduction/horizons/horizon_compare.py \
        [--audio output/audio_dump/full_slim] [--tlm output/tlm/d0/test1000/frame_probs.pt]
    .venv/bin/python reproduction/horizons/make_horizon_figures.py
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "reproduction"))
from src.common.metrics import sweep, write_table  # noqa: E402
from src.tlm.evaluate import aligned_for  # noqa: E402
from src.common.dumps import load_dump  # noqa: E402
from src.baselines.timer import timer_probs  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
HORIZONS = (240, 480, 960)
TARGETS = (25, 20, 10)
MODEL_THR = (0.05, 0.7, 40)   # the EPA sweep used for every model table
TIMER_THR = (0.01, 1.0, 100)  # tau = 8 s * thr in 80 ms steps (reproduction/timers/ uses 160 ms steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", default=os.path.join(ROOT, "output/audio_dump/full_slim"), help="audio dump dir (full test set)")
    ap.add_argument("--tlm", default=os.path.join(ROOT, "output/tlm/d0/test1000/frame_probs.pt"), help="tlm.evaluate frame_probs.pt, d = 0")
    ap.add_argument("--processed", default=os.path.join(ROOT, "data/dump_full/spokenwoz/processed_test.json"))
    args = ap.parse_args()
    proc = json.load(open(args.processed))
    audio_probs, audio_al = load_dump(args.audio)
    tlm = torch.load(args.tlm)
    keys = sorted(k for k in audio_probs if k in tlm and k in proc)
    al, sys_probs = {}, {"audio": {}, "timer": {}, "tlm": {}}
    for k in keys:
        a = aligned_for(proc[k]["ch0"]["segments"])[0]
        ad = audio_al[k].astype(a.dtype)
        assert len(ad) == len(a) and (ad == a).all(), f"{k}: audio grid differs from the T-LM grid"
        al[k] = a
        sys_probs["audio"][k] = audio_probs[k]
        sys_probs["tlm"][k] = tlm[k].float().numpy()
        sys_probs["timer"][k] = timer_probs(a)
    print(f"{len(keys)} dialogues")
    res = {}
    for h in HORIZONS:
        for name, pr in sys_probs.items():
            n, nt, rows = sweep(pr, al, h, thr=TIMER_THR if name == "timer" else MODEL_THR)
            write_table(os.path.join(OUT, f"epa_metrics_{name}_h{h}_test{len(keys)}"), f"{name}_h{h}", n, nt, rows)
            res[(h, name)] = (nt, {t: min(rows, key=lambda r: abs(r["ERC"] - t)) for t in TARGETS})
    with open(os.path.join(OUT, "horizon_compare.txt"), "w") as f:
        nt = res[(960, "audio")][0]
        f.write(f"# HEA at matched ERC, {len(keys)} test dialogues / {nt} user turns (repo 1 s filter), same turns for every cell.\n"
                "# Audio EPA and T-LM (d = 0) trained for h = 960 only: 240 / 480 are diagnostic (label window + metric change).\n"
                "# Timer: fire tau s after the user turn starts and stay on. Cell: HEA (actual ERC) [MRA ms, PAR %]; tau for the timer.\n"
                "# '*' = ERC more than 2 points from the target (not reachable on the threshold grid).\n")
        for t in TARGETS:
            f.write(f"\n## ERC ~ {t}\n   h(ms) | {'audio EPA':>26} | {'fixed timer':>34} | {'T-LM d=0':>26}\n")
            for h in HORIZONS:
                cells = []
                for name in ("audio", "timer", "tlm"):
                    r = res[(h, name)][1][t]
                    star = "*" if abs(r["ERC"] - t) > 2 else " "
                    c = f"{r['HEA']:5.1f} ({r['ERC']:4.1f}){star} [{r['MRA_ms']:4.0f}, {r['PAR']:4.1f}]"
                    if name == "timer":
                        c += f" tau {8 * r['thr']:.2f}s"
                    cells.append(c)
                f.write(f"   {h:5d} | {cells[0]:>26} | {cells[1]:>34} | {cells[2]:>26}\n")
    json.dump({f"{h}_{n}": {str(t): r for t, r in v[1].items()} for (h, n), v in res.items()},
              open(os.path.join(OUT, "horizon_compare.json"), "w"), indent=1)
    print(open(os.path.join(OUT, "horizon_compare.txt")).read())


if __name__ == "__main__":
    main()
