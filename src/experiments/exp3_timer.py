"""exp3 — The fixed-timer baseline

WHAT      A rule with no model: "tau seconds after the user turn starts, say the turn ends within h, and stay on".
          Scored with the same sweep as the models (score = elapsed / 8 s, so the threshold sweep is a sweep over
          tau).  Its HEA at horizon h is the share of scored turns longer than tau + h - 80 ms, i.e. it measures how
          much of "HEA at matched ERC" is explained by the turn-length distribution alone.
HOW       Turn frames from the audio pipeline's processed_test.json (same grid and labels as every other table);
          src/baselines/timer.py builds the score, src/common/metrics.py sweeps it.
REQUIRES  data/dump_full/spokenwoz/processed_test.json (from exp1, full test set).
MODELS    none.
OUTPUTS   results/timers/epa_metrics_timer_fixed_h<H>_min<MT>.{txt,json}     full test set, for every horizon in
                                                                            HORIZONS and both metric filters
          results/timers/epa_metrics_timer_fixed_h<H>_min<MT>_test50.{txt,json}   pinned 50, horizons in PINNED_HORIZONS
RUN       python src/experiments/exp3_timer.py                              (~2 min on a laptop)
"""

import json
import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.common.experiment import settings, stage  # noqa: E402
from src.common.paths import read_ids  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["tables"]
HORIZONS = [
    240,
    320,
    480,
    640,
    960,
    1280,
    1600,
    1920,
    2240,
    2560,
]  # ms; every EPA horizon (640 / 1280 are the paper's Table 1 horizons, 960 the checkpoint's)
PINNED_HORIZONS = [
    240,
    480,
    960,
    1600,
    2560,
]  # horizons also scored on the pinned 50 (exp2's decomposition tables: its ABLATION_HORIZONS_MS)
TAU_THR = (
    0.02,
    1.0,
    50,
)  # threshold grid (start, stop, steps); tau = 8 s * thr, so this is tau 0.16 ... 8 s in 160 ms steps
FILTERS = (
    "paper",
    "repo",
)  # metric filter: "paper" = only turns longer than h; "repo" = turns >= 1 s
PROCESSED_TEST = "data/dump_full/spokenwoz/processed_test.json"
PINNED_IDS = "results/selected_50_dialogues.txt"
ERC_TARGETS = (25, 20, 10)
OUT_DIR = "results/timers"
# ==================================================================================


def main():
    stages, _ = settings(globals(), __doc__)
    if not stage("tables", stages):
        return
    from src.baselines.timer import SCALE_S, timer_probs
    from src.common.metrics import matched_rows, sweep, write_table
    from src.tlm.evaluate import aligned_for

    os.makedirs(OUT_DIR, exist_ok=True)
    proc = json.load(open(PROCESSED_TEST))
    for tag, ids, horizons in (
        ("", None, HORIZONS),
        ("_test50", set(read_ids(PINNED_IDS)), PINNED_HORIZONS),
    ):
        keys = sorted(k for k in proc if ids is None or k in ids)
        aligned = {k: aligned_for(proc[k]["ch0"]["segments"])[0] for k in keys}
        probs = {k: timer_probs(a) for k, a in aligned.items()}
        for h in horizons:
            for flt in FILTERS:
                mt = h / 1000.0 if flt == "paper" else 1.0
                n, nt, rows = sweep(probs, aligned, h, thr=TAU_THR, min_turn_length=mt)
                name = f"timer_fixed_h{h}_min{mt:g}{tag}"
                write_table(
                    os.path.join(OUT_DIR, f"epa_metrics_{name}"),
                    name,
                    n,
                    nt,
                    rows,
                    extra={"min_turn_length": mt, "tau_s": "8 * thr"},
                )
                m = matched_rows(rows, ERC_TARGETS)
                print(
                    f"{name}: {n} dialogues / {nt} turns | "
                    + " | ".join(
                        f"ERC~{t}: HEA {m[t]['HEA']} (tau {SCALE_S * m[t]['thr']:.2f} s)"
                        for t in ERC_TARGETS
                    )
                )


if __name__ == "__main__":
    main()
