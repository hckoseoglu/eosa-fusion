"""exp4 — Audio EPA vs fixed timer vs T-LM by horizon, on the same turns

WHAT      HEA at matched ERC for the three systems at every horizon of HORIZONS, on exactly the same test dialogues
          and turns (the ones that have an audio dump).  Shows where the learned models beat the turn-length prior.
HOW       Per horizon h: the audio dump (h = 960 checkpoint) and the T-LM trained for h at d = 0 are scored with the
          label window of h; the timer score is rebuilt per frame.  The T-LM is horizon-matched; the audio model is
          trained for h = 960 only, so its other horizons are diagnostic (same model, different label window and
          metric).
REQUIRES  output/audio_dump/full_slim (exp1), output/tlm/h<H>/d0/test1000/frame_probs.pt for every horizon (exp2
          evaluate), data/dump_full/spokenwoz/processed_test.json (exp1).
MODELS    audio: the EPA h = 960 checkpoint (exp1); text: the T-LMs trained at 0 ms delay, one per horizon (exp2);
          timer: rule.
OUTPUTS   results/horizons/epa_metrics_<system>_h<H>_test<N>.{txt,json}   one sweep per system and horizon
          results/horizons/horizon_compare.{txt,json}                        HEA at matched ERC, all cells
          results/horizons/hea_by_horizon.png, hea_by_horizon_table.png     figures
RUN       python src/experiments/exp4_horizons.py                           (~3 min on a laptop CPU)
"""

import json
import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.common.experiment import settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["compare", "figures"]
HORIZONS = [240, 320, 480, 640, 960, 1280, 1600, 1920, 2240, 2560]  # ms, multiples of the 80 ms frame (a T-LM must exist for each)
ERC_TARGETS = (25, 20, 10)  # ERC budgets at which HEA is compared
AUDIO_DUMP = "output/audio_dump/full_slim"  # exp1, full test set: the released h = 960 checkpoint, scored at every h
AUDIO_MATCHED_DUMP = "output/audio_train/dump_fcall_test1000_h{h}_slim"  # exp6: the head trained for h of our 10-head
# audio model (SpokenWOZ-only, the paper's recipe); None = leave this system out
TLM_PROBS = "output/tlm/h{h}/d0/test1000/frame_probs.pt"  # train/tlm: the T-LM trained for horizon h at 0 ms delay, full test set
TLM_MIXED_PROBS = "output/tlm/h{h}/dmix/test1000_d0/frame_probs.pt"  # the mixed-delay T-LM of horizon h (train_mixed) scored
# at 0 ms delay: the latency-agnostic text model next to the delay-matched one; None = leave this system out
PROCESSED_TEST = "data/dump_full/spokenwoz/processed_test.json"
MODEL_THR = None  # threshold grid of the model tables: None = the common grid THR of src/common/metrics.py (0.01-0.04 +
# the paper's 40 points on 0.05-0.7); a (first, last, n) segment or a tuple of segments overrides it
TIMER_THR = (0.01, 1.0, 100)  # tau = 8 s * thr in 80 ms steps (one frame)
MIN_TURN_LENGTH = 1.0  # metric filter (repo default)
AUDIO_HORIZON_MS = 960  # the horizon the audio checkpoint was trained for (its other horizons are diagnostic)

OUT_DIR = "results/horizons"
# ==================================================================================


def compare():
    import torch
    from src.baselines.timer import SCALE_S, timer_probs
    from src.common.dumps import ensure_slim, load_dump
    from src.common.metrics import THR, sweep, write_table
    from src.tlm.evaluate import aligned_for

    proc = json.load(open(PROCESSED_TEST))
    audio_probs, audio_al = load_dump(ensure_slim(AUDIO_DUMP) or AUDIO_DUMP)
    tlm = {h: torch.load(TLM_PROBS.format(h=h)) for h in HORIZONS}  # one horizon-matched T-LM per h
    matched = {h: load_dump(AUDIO_MATCHED_DUMP.format(h=h))[0] for h in HORIZONS} if AUDIO_MATCHED_DUMP else {}
    mixed_tlm = {h: torch.load(TLM_MIXED_PROBS.format(h=h)) for h in HORIZONS} if TLM_MIXED_PROBS else {}
    keys = sorted(k for k in audio_probs if k in proc and all(k in tlm[h] for h in HORIZONS)
                  and all(k in matched[h] for h in matched) and all(k in mixed_tlm[h] for h in mixed_tlm))
    al, sys_probs = {}, {"audio": {}, "timer": {}}
    for k in keys:
        a = aligned_for(proc[k]["ch0"]["segments"])[0]
        assert (
            len(audio_al[k]) == len(a) and (audio_al[k].astype(a.dtype) == a).all()
        ), f"{k}: audio grid differs from the T-LM grid"
        al[k] = a
        sys_probs["audio"][k] = audio_probs[k]
        sys_probs["timer"][k] = timer_probs(a)
    print(f"{len(keys)} dialogues")
    res = {}
    for h in HORIZONS:
        sys_probs["tlm"] = {k: tlm[h][k].float().numpy() for k in keys}
        if matched:
            sys_probs["audio_matched"] = {k: matched[h][k] for k in keys}
        if mixed_tlm:
            sys_probs["tlm_mixed"] = {k: mixed_tlm[h][k].float().numpy() for k in keys}
        for name, pr in sys_probs.items():
            n, nt, rows = sweep(
                pr,
                al,
                h,
                thr=TIMER_THR if name == "timer" else (MODEL_THR or THR),
                min_turn_length=MIN_TURN_LENGTH,
            )
            write_table(
                os.path.join(OUT_DIR, f"epa_metrics_{name}_h{h}_test{len(keys)}"),
                f"{name}_h{h}",
                n,
                nt,
                rows,
            )
            res[(h, name)] = (
                nt,
                {t: min(rows, key=lambda r: abs(r["ERC"] - t)) for t in ERC_TARGETS},
            )
    with open(os.path.join(OUT_DIR, "horizon_compare.txt"), "w") as f:
        f.write(
            f"# HEA at matched ERC, {len(keys)} test dialogues / {res[(HORIZONS[-1], 'audio')][0]} user turns (turns >= {MIN_TURN_LENGTH} s), same turns for every cell.\n"
            f"# T-LM (d = 0): one model per horizon, trained for that h.  Audio EPA: the released h = {AUDIO_HORIZON_MS} checkpoint at every h (other horizons diagnostic).\n"
            + ("# Audio matched: train/audio's 10-head audio model (SpokenWOZ train split, the paper's recipe), the head trained for h.\n" if matched else "")
            + ("# T-LM mixed: the mixed-delay T-LM of h (one constant delay per training turn, never told the latency), scored at 0 ms.\n" if mixed_tlm else "")
            + "# Timer: fire tau s after the user turn starts and stay on. Cell: HEA (actual ERC) [MRA ms, PAR %]; tau for the timer.\n"
            "# '*' = ERC more than 2 points from the target (not reachable on the threshold grid).  src/experiments/exp4_horizons.py\n"
        )
        cols = [("audio", "audio EPA", 26), ("timer", "fixed timer", 34), ("tlm", "T-LM d=0", 26)]
        cols += [("audio_matched", "audio matched", 26)] if matched else []
        cols += [("tlm_mixed", "T-LM mixed, d=0", 26)] if mixed_tlm else []
        names = tuple(c[0] for c in cols)
        for t in ERC_TARGETS:
            f.write(f"\n## ERC ~ {t}\n   h(ms) | " + " | ".join(f"{label:>{w}}" for _, label, w in cols) + "\n")
            for h in HORIZONS:
                cells = []
                for name in names:
                    r = res[(h, name)][1][t]
                    star = "*" if abs(r["ERC"] - t) > 2 else " "
                    c = (
                        f"{r['HEA']:5.1f} ({r['ERC']:4.1f}){star} [{r['MRA_ms']:4.0f}, {r['PAR']:4.1f}]"
                        + (f" tau {SCALE_S * r['thr']:.2f}s" if name == "timer" else "")
                    )
                    cells.append(c)
                f.write(f"   {h:5d} | " + " | ".join(f"{c:>{w}}" for c, (_, _, w) in zip(cells, cols)) + "\n")
    json.dump(
        {f"{h}_{n}": {str(t): r for t, r in v[1].items()} for (h, n), v in res.items()},
        open(os.path.join(OUT_DIR, "horizon_compare.json"), "w"),
        indent=1,
    )
    print(open(os.path.join(OUT_DIR, "horizon_compare.txt")).read())


def figures():
    from src.baselines.timer import SCALE_S
    from src.common.plotting import (
        BLUE,
        BLUE_LIGHT,
        GRID,
        INK,
        INK2,
        MUTED,
        ORANGE,
        SURFACE,
        new_figure,
        percent_axis,
        save,
        style_axes,
    )

    res = json.load(open(os.path.join(OUT_DIR, "horizon_compare.json")))
    systems = [
        ("tlm", "T-LM (0 ms delay)", BLUE, "-", "o"),
        ("audio", "Audio EPA (released, h = 960)", MUTED, "-", "o"),
        ("timer", "Fixed timer", INK2, (0, (2, 2)), "s"),
    ]
    if f"{HORIZONS[0]}_audio_matched" in res:
        systems.insert(2, ("audio_matched", "Audio EPA (matched)", ORANGE, "-", "D"))
    if f"{HORIZONS[0]}_tlm_mixed" in res:
        systems.insert(1, ("tlm_mixed", "T-LM, mixed delay (0 ms)", BLUE_LIGHT, (0, (4, 2)), "o"))
    hea = lambda name, h, t: res[f"{h}_{name}"][str(t)]["HEA"]
    fig, axes = new_figure(
        1, len(ERC_TARGETS), figsize=(10.5, 3.9), dpi=200, sharey=True
    )
    x = range(len(HORIZONS))
    for ax, t in zip(axes, ERC_TARGETS):
        style_axes(ax)
        ends = []
        for name, label, color, ls, mk in systems:
            ys = [   # a cell whose ERC is off the target by > 2 (starred in the table) is not drawn
                hea(name, h, t) if abs(res[f"{h}_{name}"][str(t)]["ERC"] - t) <= 2 else float("nan")
                for h in HORIZONS
            ]
            ax.plot(
                list(x),
                ys,
                color=color,
                lw=2,
                ls=ls,
                marker=mk,
                ms=6,
                mec=SURFACE,
                mew=1.5,
                zorder=3,
                label=label,
            )
            ends.append(next((v for v in reversed(ys) if v == v), ys[-1]))   # last drawn value
        order = sorted(range(len(ends)), key=lambda i: ends[i])
        ly = [ends[i] for i in order]
        for j in range(1, len(ly)):
            ly[j] = max(ly[j], ly[j - 1] + 4.0)
        for j, i in enumerate(order):
            ax.annotate(
                f"{ends[i]:.1f}",
                (x[-1], ends[i]),
                xytext=(x[-1] + 0.12, ly[j]),
                textcoords="data",
                va="center",
                color=INK,
                fontsize=9,
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(h) for h in HORIZONS], fontsize=8, rotation=60)
        ax.set_xlim(-0.25, len(HORIZONS) - 0.55)
        ax.set_title(f"ERC ≈ {t}", loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Horizon h (ms)")
    percent_axis(axes[0], 0, 80)
    axes[0].set_ylabel("HEA at matched ERC")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(
        h_,
        l_,
        loc="upper right",
        ncol=len(systems),
        frameon=False,
        fontsize=10 if len(systems) <= 3 else (9 if len(systems) == 4 else 8),
        bbox_to_anchor=(0.995, 0.955),
    )
    fig.suptitle(
        "HEA by horizon, SpokenWOZ test (same turns for every system)",
        x=0.01,
        y=0.995,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.text(
        0.01,
        0.005,
        f"T-LM: one model per horizon (d = 0).  Audio EPA (released): trained for h = {AUDIO_HORIZON_MS} ms only, other horizons evaluated without retraining."
        + ("\nAudio EPA (matched): the 10-head model's head for h." if any(s[0] == "audio_matched" for s in systems) else "")
        + ("  T-LM mixed: trained with one random delay per turn, never told the latency." if any(s[0] == "tlm_mixed" for s in systems) else ""),
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.06 if len(systems) > 3 else 0.03, 1, 0.9))
    print("wrote", save(fig, os.path.join(OUT_DIR, "hea_by_horizon.png")))
    # table figure
    matched = any(s[0] == "audio_matched" for s in systems)
    mixed = any(s[0] == "tlm_mixed" for s in systems)
    star = lambda name, h, t: "*" if abs(res[f"{h}_{name}"][str(t)]["ERC"] - t) > 2 else ""   # budget not reached
    cell = [
        [
            str(t),
            str(h),
            f"{hea('audio', h, t):.1f}%{star('audio', h, t)}",
            f"{hea('timer', h, t):.1f}%{star('timer', h, t)} (τ {SCALE_S * res[f'{h}_timer'][str(t)]['thr']:.2f} s)",
            f"{hea('tlm', h, t):.1f}%{star('tlm', h, t)}",
        ]
        + ([f"{hea('audio_matched', h, t):.1f}%{star('audio_matched', h, t)}"] if matched else [])
        + ([f"{hea('tlm_mixed', h, t):.1f}%{star('tlm_mixed', h, t)}"] if mixed else [])
        for t in ERC_TARGETS
        for h in HORIZONS
    ]
    fig, ax = new_figure(figsize=(7.0 + 1.8 * matched + 1.6 * mixed, 0.27 * len(cell) + 1.0), dpi=200)
    ax.axis("off")
    tbl = ax.table(
        cellText=cell,
        colLabels=["ERC ≈", "h (ms)", "Audio (released)", "Fixed timer", "T-LM (0 ms)"]
        + (["Audio (matched)"] if matched else []) + (["T-LM mixed (0 ms)"] if mixed else []),
        colWidths=[0.08, 0.1, 0.19, 0.25, 0.16] + ([0.19] if matched else []) + ([0.19] if mixed else []),
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.3)
    for (r, c), cl in tbl.get_celld().items():
        cl.set_edgecolor(GRID)
        cl.set_facecolor(SURFACE)
        cl.get_text().set_color(INK)
        if r == 0:
            cl.get_text().set_fontweight("bold")
            cl.set_facecolor("#f1f0ec")
        elif c >= 2 and "%*" not in cell[r - 1][c] and float(cell[r - 1][c].split("%")[0]) == max(
            float(cell[r - 1][i].split("%")[0]) for i in range(2, len(cell[r - 1])) if "%*" not in cell[r - 1][i]
        ):
            cl.get_text().set_fontweight("bold")
    ax.set_title(
        "HEA at matched ERC by horizon (best per row in bold; * = ERC off the target by > 2, not compared)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUT_DIR, "hea_by_horizon_table.png"),
        facecolor=SURFACE,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    print("wrote", os.path.join(OUT_DIR, "hea_by_horizon_table.png"))


def main():
    stages, _ = settings(globals(), __doc__)
    os.makedirs(OUT_DIR, exist_ok=True)
    if stage("compare", stages):
        compare()
    if stage("figures", stages):
        figures()


if __name__ == "__main__":
    main()
