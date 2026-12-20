"""exp2 — T-LM: the timing-aware text model across horizons and ASR delays (tables, figures, worked example)

WHAT      The report tables and figures of the T-LM grid: one GPT-2 + <tick> model per (EPA horizon h, constant ASR
          delay d) cell and two ablations per ablation horizon (ticks only; ticks + dialogue context), all trained
          by src/train/tlm.py with one recipe.  HEA at matched ERC for every cell, the report horizon against the
          audio checkpoint, the decomposition of the score (timer -> ticks -> + context -> + words) per horizon, and
          a worked example of the token stream.
HOW       tables / figures read the per-model sweep tables src/train/tlm.py wrote to results/tlm/h<H>/ (plus the
          audio tables of exp1 and the timer tables of exp3); example builds one turn's stream from src.tlm.data.
REQUIRES  src/train/tlm.py (stages train, ablations, evaluate) for every cell of HORIZONS_MS x DELAYS_MS and every
          ablation of ABLATION_HORIZONS_MS; results/audio/* (exp1); results/timers/* (exp3).  CPU, minutes.
MODELS    the T-LMs of src/train/tlm.py (output/tlm/h<H>/<model>/best); the audio EPA rows are the released h = 960
          checkpoint (exp1), which exists for that horizon only.
OUTPUTS   results/tlm/tlm_by_horizon_matched_erc.txt               HEA at matched ERC for every (h, d) cell + dev AUC
          results/tlm/tlm_hea_by_horizon_and_delay.png             the same at ERC ~ HEATMAP_ERC, as a heat map
          results/tlm/tlm_vs_audio_matched_erc_h960.txt            T-LM at every delay vs audio (full test + pinned 50)
          results/tlm/decomposition_matched_erc_h<H>.txt           timer / ticks-only / + context / full / audio, per ablation horizon
          results/tlm/decomposition_by_horizon.txt                 the same decomposition across the ablation horizons
          results/tlm/tlm_hea_vs_asr_delay.png, tlm_vs_audio_hea_table.png,
          results/tlm/tlm_decomposition_bars.png, tlm_decomposition_waterfall.png     (h = REPORT_HORIZON_MS)
          results/tlm/tick_stream_example.txt                     the worked example of the token stream
RUN       python src/experiments/exp2_tlm.py                      # tables, figures, example
          python src/experiments/exp2_tlm.py --stages tables
"""

import json
import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.common.experiment import settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["tables", "figures", "example"]
DELAYS_MS = [
    0,
    240,
    480,
    720,
    960,
    1440,
    1920,
]  # constant ASR delays (ms, multiples of 80); one T-LM per (horizon, delay) cell
HORIZONS_MS = [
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
]  # EPA horizons (ms, multiples of 80): the label is 1 on the last h/80 frames of the VAD-refined turn
REPORT_HORIZON_MS = 960  # horizon of the h-specific tables / figures (the released audio checkpoint exists only here)
ABLATION_HORIZONS_MS = [240, 480, 960, 1600, 2560]  # horizons with the two ablations (src/train/tlm.py, d = 0)
ERC_TARGETS = (25, 20, 10)
WATERFALL_ERC = 25  # ERC budget of the decomposition waterfall figure
HEATMAP_ERC = 25  # ERC budget of the horizon x delay heat map
EXAMPLE_DELAYS = (0, 240, 960)  # ASR delays shown in the worked token-stream example
OUT_DIR = "results/tlm"  # the per-model sweep tables of src/train/tlm.py live in results/tlm/h<H>/; the report tables here
# ==================================================================================


def rdir(h):
    return f"{OUT_DIR}/h{h}"


def main():
    stages, _ = settings(globals(), __doc__)
    os.makedirs(OUT_DIR, exist_ok=True)
    if stage("tables", stages):
        tables()
    if stage("figures", stages):
        figures()
        heatmap()
        heatmap(mixed=True)
    if stage("example", stages):
        example()


# ----------------------------------------------------------------------------- tables
def _table(name, split, h=None):
    from src.common.metrics import read_table

    h = REPORT_HORIZON_MS if h is None else h
    return read_table(os.path.join(rdir(h), f"epa_metrics_tlm_{name}_{split}_h{h}.txt"))


def _audio(split):
    from src.common.metrics import read_table

    return read_table(
        os.path.join(
            "results/audio",
            f"epa_metrics_audio_{'test1000' if split == 'test1000' else 'test50'}_h{REPORT_HORIZON_MS}.txt",
        )
    )


def _timer(split, h=None):
    from src.common.metrics import read_table

    h = REPORT_HORIZON_MS if h is None else h
    return read_table(
        os.path.join(
            "results/timers",
            f"epa_metrics_timer_fixed_h{h}_min1{'_test50' if split == 'test50' else ''}.txt",
        )
    )


def _val_auc(model, h=None):
    h = REPORT_HORIZON_MS if h is None else h
    return json.load(open(os.path.join(rdir(h), f"best_val_tlm_{model}.json")))["auc"]


def _cell_rows(h, d, split="test1000"):
    """Sweep rows of the cell (h, d), or None while the cell has not been evaluated yet."""
    from src.common.metrics import read_table

    p = os.path.join(rdir(h), f"epa_metrics_tlm_d{d}_{split}_h{h}.txt")
    return read_table(p) if os.path.exists(p) else None


def tables():
    from src.common.metrics import matched_header, matched_line

    # 1. every (h, d) cell: HEA at matched ERC + dev AUC
    m = lambda rows, t: min(rows, key=lambda r: abs(r["ERC"] - t))
    L = [
        "# T-LM, one model per (EPA horizon h, constant ASR delay d) cell, same recipe (GPT-2 + <tick> + staleness embedding, raw ASR",
        "# timestamps, VAD-clock labels, SpokenWOZ train split, early-stopped on dev frame AUC); the label window is the last h/80 frames.",
        "# Full test set (eval set test1000), metric filter: user turns >= 1 s.  Cell = HEA at the matched-ERC row; '*' = |ERC - target| > 2;",
        "# n/a = cell not trained yet.  src/experiments/exp2_tlm.py --stages tables",
    ]
    corner = "d \\ h"
    head = f"{corner:>8} | " + " | ".join(f"{h:6d}" for h in HORIZONS_MS)
    for t in ERC_TARGETS:
        L += ["", f"## HEA, ERC ~ {t}: rows = ASR delay (ms), columns = horizon (ms)", head]
        for d in DELAYS_MS:
            cs = []
            for h in HORIZONS_MS:
                rows = _cell_rows(h, d)
                if rows is None:
                    cs.append("   n/a")
                    continue
                r = m(rows, t)
                cs.append(f"{r['HEA']:5.1f}{'*' if abs(r['ERC'] - t) > 2 else ' '}")
            L.append(f"{d:8d} | " + " | ".join(cs))
    L += ["", "## dev frame AUC of each model (early-stopping criterion)", head]
    for d in DELAYS_MS:
        cs = []
        for h in HORIZONS_MS:
            p = os.path.join(rdir(h), f"best_val_tlm_d{d}.json")
            cs.append(f"{json.load(open(p))['auc']:6.3f}" if os.path.exists(p) else "   n/a")
        L.append(f"{d:8d} | " + " | ".join(cs))
    open(os.path.join(OUT_DIR, "tlm_by_horizon_matched_erc.txt"), "w").write("\n".join(L) + "\n")
    print("wrote", OUT_DIR + "/tlm_by_horizon_matched_erc.txt")

    # 2. the report horizon: T-LM at every delay vs the audio checkpoint
    H = REPORT_HORIZON_MS
    W = 45
    L = [
        f"# Timing-aware text model (T-LM) vs audio EPA, h = {H} ms.  Per ERC target: thr MRA PAR HEA (ERC reached); PAR is a cost.",
        "# T-LM: GPT-2 + <tick> per word-free 80 ms frame + staleness embedding, raw ASR timestamps, VAD-clock labels, trained on",
        f"# the SpokenWOZ train split (4,200 dialogues) for h = {H} at ONE constant ASR delay d, early-stopped on dev frame AUC,",
        "# evaluated at the same d.  Audio has no delay.  src/experiments/exp2_tlm.py --stages tables",
    ]
    for split, title in (
        ("test1000", "FULL TEST SET (eval set test1000)"),
        ("test50", "PINNED 50 (eval set test50)"),
    ):
        L += [
            "",
            f"## {title}",
            matched_header(W),
            matched_line("audio EPA (frozen, no delay)", _audio(split), W),
        ]
        for d in DELAYS_MS:
            L.append(
                matched_line(
                    f"T-LM d={d:<4d} (val frame AUC {_val_auc(f'd{d}'):.3f})",
                    _table(f"d{d}", split),
                    W,
                )
            )
        if os.path.exists(os.path.join(rdir(H), f"epa_metrics_tlm_dmix_at0_{split}_h{H}.txt")):
            L.append("")
            for d in DELAYS_MS:   # the mixed-delay model (never told the latency), scored at each constant delay
                L.append(
                    matched_line(
                        f"T-LM mixed, scored at d={d:<4d} (val AUC {_val_auc('dmix'):.3f})",
                        _table(f"dmix_at{d}", split),
                        W,
                    )
                )
    open(os.path.join(OUT_DIR, f"tlm_vs_audio_matched_erc_h{H}.txt"), "w").write(
        "\n".join(L) + "\n"
    )
    # 3. decomposition at the ablation horizon(s)
    W = 47
    for H in ABLATION_HORIZONS_MS:
        if not os.path.exists(os.path.join(rdir(H), f"epa_metrics_tlm_d0_nowords_noctx_test1000_h{H}.txt")):
            print(f"decomposition at h = {H}: ablations not evaluated yet, skipped")
            continue
        L = [
            f"# Where the text model's score comes from: elapsed time (ticks) -> + dialogue context -> + current-turn words. h = {H} ms, d = 0.",
            "# Same recipe/data as the T-LM; 'timer' is the fixed rule of exp3 (score = elapsed / 8 s).",
            "# Per ERC target: thr MRA PAR HEA (ERC reached).  src/experiments/exp2_tlm.py --stages tables",
        ]
        for split, title in (
            ("test1000", "FULL TEST SET (eval set test1000)"),
            ("test50", "PINNED 50 (eval set test50)"),
        ):
            L += [
                "",
                f"## {title}",
                matched_header(W),
                matched_line("timer: on tau s after turn start, stay on", _timer(split, H), W),
                matched_line(
                    f"A: ticks only (learned prior, val AUC {_val_auc('d0_ticksonly', H):.3f})",
                    _table("d0_nowords_noctx", split, H),
                    W,
                ),
                matched_line(
                    f"B: ticks + dialogue context (val AUC {_val_auc('d0_ctxticks', H):.3f})",
                    _table("d0_nowords", split, H),
                    W,
                ),
                matched_line(
                    f"full T-LM d=0: + current-turn words ({_val_auc('d0', H):.3f})",
                    _table("d0", split, H),
                    W,
                ),
            ]
            if H == REPORT_HORIZON_MS:
                L.append(matched_line("audio EPA (frozen)", _audio(split), W))
        open(os.path.join(OUT_DIR, f"decomposition_matched_erc_h{H}.txt"), "w").write(
            "\n".join(L) + "\n"
        )
    # 4. the decomposition across the ablation horizons (full test set): one number per system and horizon
    done = [
        H
        for H in ABLATION_HORIZONS_MS
        if os.path.exists(os.path.join(rdir(H), f"epa_metrics_tlm_d0_nowords_noctx_test1000_h{H}.txt"))
    ]
    if done:
        systems = (
            ("timer (fixed rule)", lambda H: _timer("test1000", H), None),
            ("A: ticks only", lambda H: _table("d0_nowords_noctx", "test1000", H), "d0_ticksonly"),
            ("B: ticks + dialogue context", lambda H: _table("d0_nowords", "test1000", H), "d0_ctxticks"),
            ("full T-LM: + current-turn words", lambda H: _table("d0", "test1000", H), "d0"),
        )
        L = [
            "# Where the text model's score comes from, by horizon (d = 0, full test set, turns >= 1 s): HEA at the matched-ERC",
            "# row of each system; '*' = |ERC - target| > 2.  A / B / full are the same recipe minus the ablated input, one model per",
            "# (ablation, horizon); the timer is exp3's fixed rule.  src/experiments/exp2_tlm.py --stages tables",
        ]
        for t in (25, 20, 10):
            L += [
                "",
                f"## HEA, ERC ~ {t}: rows = system, columns = horizon (ms)",
                f"{'system':36s} | " + " | ".join(f"{H:6d}" for H in done),
            ]
            for name, get, _ in systems:
                cells = []
                for H in done:
                    r = m(get(H), t)
                    cells.append(f"{r['HEA']:5.1f}{'*' if abs(r['ERC'] - t) > 2 else ' '}")
                L.append(f"{name:36s} | " + " | ".join(cells))
            if REPORT_HORIZON_MS in done:
                cells = [
                    f"{m(_audio('test1000'), t)['HEA']:5.1f} " if H == REPORT_HORIZON_MS else "   n/a"
                    for H in done
                ]
                L.append(f"{'audio EPA (h = 960 checkpoint)':36s} | " + " | ".join(cells))
        L += ["", "## dev frame AUC of each model", f"{'system':36s} | " + " | ".join(f"{H:6d}" for H in done)]
        for name, _, model in systems[1:]:
            L.append(f"{name:36s} | " + " | ".join(f"{_val_auc(model, H):6.3f}" for H in done))
        open(os.path.join(OUT_DIR, "decomposition_by_horizon.txt"), "w").write("\n".join(L) + "\n")
    print(
        "wrote",
        OUT_DIR
        + f"/tlm_vs_audio_matched_erc_h{REPORT_HORIZON_MS}.txt, decomposition_matched_erc_h{{{','.join(map(str, done))}}}.txt"
        + (", decomposition_by_horizon.txt" if done else ""),
    )
    # 5. the mixed-delay model (one per horizon, trained with one delay per turn drawn from the delay list) evaluated
    #    at every constant delay, against the model trained at that constant delay
    from src.common.metrics import read_table

    mixed = lambda h, d: (lambda p: read_table(p) if os.path.exists(p) else None)(
        os.path.join(rdir(h), f"epa_metrics_tlm_dmix_at{d}_test1000_h{h}.txt")
    )
    hs = [h for h in HORIZONS_MS if any(mixed(h, d) for d in DELAYS_MS)]
    if hs:
        L = [
            "# Mixed-delay T-LM (src/train/tlm.py stage train_mixed: one model per horizon, every training turn at one constant delay",
            "# drawn uniformly from the delay list, so the model never knows the latency) evaluated at each constant ASR delay, against",
            "# the model trained at that delay.  Full test set, turns >= 1 s, HEA at the matched-ERC row; '*' = |ERC - target| > 2.",
            "# src/experiments/exp2_tlm.py --stages tables",
        ]
        for t in ERC_TARGETS:
            for title, get in (
                (f"mixed-delay model, HEA at ERC ~ {t}", lambda h, d: mixed(h, d)),
                (f"mixed - constant-delay model, HEA at ERC ~ {t}", None),
            ):
                L += ["", f"## {title}: rows = horizon (ms), columns = evaluation delay (ms)",
                      f"{'h \\ d':>8} | " + " | ".join(f"{d:6d}" for d in DELAYS_MS)]
                for h in hs:
                    cs = []
                    for d in DELAYS_MS:
                        rm, rc = mixed(h, d), _cell_rows(h, d)
                        if rm is None or (get is None and rc is None):
                            cs.append("   n/a")
                            continue
                        a = m(rm, t)
                        if get is None:
                            b = m(rc, t)
                            cs.append(f"{a['HEA'] - b['HEA']:+6.1f}")
                        else:
                            cs.append(f"{a['HEA']:5.1f}{'*' if abs(a['ERC'] - t) > 2 else ' '}")
                    L.append(f"{h:8d} | " + " | ".join(cs))
        L += ["", "## dev frame AUC: mixed-delay model (validated at mixed delays) | constant-delay model at d = 0",
              f"{'h':>8} | {'mixed':>6} | {'d=0':>6}"]
        for h in hs:
            pm, p0 = os.path.join(rdir(h), "best_val_tlm_dmix.json"), os.path.join(rdir(h), "best_val_tlm_d0.json")
            f = lambda p: f"{json.load(open(p))['auc']:6.3f}" if os.path.exists(p) else "   n/a"
            L.append(f"{h:8d} | {f(pm)} | {f(p0)}")
        open(os.path.join(OUT_DIR, "tlm_mixed_vs_constant_delay.txt"), "w").write("\n".join(L) + "\n")
        print("wrote", OUT_DIR + "/tlm_mixed_vs_constant_delay.txt")


# ----------------------------------------------------------------------------- heat map (every cell)
def heatmap(mixed=False):
    """HEA at ERC ~ HEATMAP_ERC over (delay, horizon); mixed = the mixed-delay model scored at each delay instead of
    the model trained at that delay."""
    import numpy as np
    from src.common.plotting import GRID, INK, SURFACE, new_figure, save
    from src.common.metrics import read_table

    def rows_of(h, d):
        if not mixed:
            return _cell_rows(h, d)
        p = os.path.join(rdir(h), f"epa_metrics_tlm_dmix_at{d}_test1000_h{h}.txt")
        return read_table(p) if os.path.exists(p) else None

    m = lambda rows, t: min(rows, key=lambda r: abs(r["ERC"] - t))
    hea = np.full((len(DELAYS_MS), len(HORIZONS_MS)), np.nan)
    for i, d in enumerate(DELAYS_MS):
        for j, h in enumerate(HORIZONS_MS):
            rows = rows_of(h, d)
            if rows is not None:
                r = m(rows, HEATMAP_ERC)
                if abs(r["ERC"] - HEATMAP_ERC) <= 2:
                    hea[i, j] = r["HEA"]
    fig, ax = new_figure(figsize=(9.0, 4.6), dpi=200)
    im = ax.imshow(hea, cmap="Blues", aspect="auto", vmin=np.nanmin(hea) - 5 if np.isfinite(hea).any() else 0, vmax=np.nanmax(hea) if np.isfinite(hea).any() else 1)
    for i in range(hea.shape[0]):
        for j in range(hea.shape[1]):
            v = hea[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color=INK, fontsize=9)
            else:
                dark = (v - (np.nanmin(hea) - 5)) / max(np.nanmax(hea) - np.nanmin(hea) + 5, 1e-6) > 0.6
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", color=SURFACE if dark else INK, fontsize=9)
    ax.set_xticks(range(len(HORIZONS_MS)))
    ax.set_xticklabels([str(h) for h in HORIZONS_MS], fontsize=9)
    ax.set_yticks(range(len(DELAYS_MS)))
    ax.set_yticklabels([str(d) for d in DELAYS_MS], fontsize=9)
    if not np.isfinite(hea).any():
        print("heat map (mixed):" if mixed else "heat map:", "no tables yet, skipped")
        return
    ax.set_xlabel("Horizon h (ms) — the model is trained for this horizon")
    ax.set_ylabel("Constant ASR delay (ms)" + (" the model is scored at" if mixed else ""))
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_edgecolor(GRID)
    cb.ax.tick_params(labelsize=8, length=0)
    ax.set_title(
        (f"Mixed-delay T-LM (one model per horizon, never told the latency), HEA at matched ERC ≈ {HEATMAP_ERC}, full test set"
         if mixed else
         f"T-LM HEA at matched ERC ≈ {HEATMAP_ERC}, one model per cell, SpokenWOZ full test set (turns ≥ 1 s)"),
        loc="left",
        color=INK,
        fontsize=11.5 if not mixed else 10.5,
        pad=10,
    )
    if np.isnan(hea).any():
        fig.text(
            0.01,
            0.005,
            f"– : ERC ≈ {HEATMAP_ERC} not reachable within ±2 on the threshold grid (src/common/metrics.py THR).",
            color=INK,
            fontsize=8.5,
        )
    print("wrote", save(fig, os.path.join(OUT_DIR, "tlm_mixed_hea_by_horizon_and_delay.png" if mixed else "tlm_hea_by_horizon_and_delay.png")))


# ----------------------------------------------------------------------------- figures
def figures():
    from src.common.metrics import matched_rows
    from src.common.plotting import (
        BLUE,
        BLUE_LIGHT,
        BLUE_PALE,
        GRAY_DARK,
        GRID,
        INK,
        INK2,
        MUTED,
        SURFACE,
        new_figure,
        percent_axis,
        save,
        style_axes,
    )

    audio = matched_rows(_audio("test1000"))
    tlm = {d: matched_rows(_table(f"d{d}", "test1000")) for d in DELAYS_MS}
    tlm_hea = [tlm[d][25]["HEA"] for d in DELAYS_MS]
    audio_hea = audio[25]["HEA"]
    # 1. HEA vs ASR delay
    fig, ax = new_figure(figsize=(7.2, 4.0), dpi=200)
    style_axes(ax)
    ax.plot(
        DELAYS_MS,
        tlm_hea,
        color=BLUE,
        lw=2,
        marker="o",
        ms=6,
        mec=SURFACE,
        mew=1.5,
        zorder=3,
    )
    ax.axhline(audio_hea, color=MUTED, lw=2, ls=(0, (5, 4)), zorder=2)
    ax.annotate(
        "Text model with timing (T-LM)",
        (DELAYS_MS[2], tlm_hea[2]),
        xytext=(6, 10),
        textcoords="offset points",
        color=INK,
        fontsize=10,
    )
    ax.text(
        DELAYS_MS[-1],
        audio_hea - 1.0,
        f"Audio EPA (no delay) {audio_hea:.1f}%",
        color=INK2,
        fontsize=10,
        ha="right",
        va="top",
    )
    for x, y in [(DELAYS_MS[0], tlm_hea[0]), (DELAYS_MS[-1], tlm_hea[-1])]:
        ax.annotate(
            f"{y:.1f}%",
            (x, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xticks(DELAYS_MS)
    ax.set_xlim(-80, DELAYS_MS[-1] + 80)
    percent_axis(ax, 40, 60, 5)
    ax.set_xlabel("Constant ASR delay (ms)")
    ax.set_ylabel("HEA at matched ERC ≈ 25")
    ax.set_title(
        "HEA at matched ERC ≈ 25 by ASR delay, SpokenWOZ full test set",
        loc="left",
        color=INK,
        fontsize=12,
        pad=12,
    )
    print("wrote", save(fig, os.path.join(OUT_DIR, "tlm_hea_vs_asr_delay.png")))
    # 2. table at 0 ms
    cell = [
        [
            str(t),
            f"{audio[t]['HEA']:.1f}%",
            f"{tlm[0][t]['HEA']:.1f}%",
            f"{tlm[0][t]['HEA'] - audio[t]['HEA']:+.1f}",
        ]
        for t in ERC_TARGETS
    ]
    fig, ax = new_figure(figsize=(5.6, 2.0), dpi=200)
    ax.axis("off")
    tbl = ax.table(
        cellText=cell,
        colLabels=["ERC ≈", "Audio EPA", "T-LM (0 ms)", "Δ HEA"],
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 1.7)
    for (r, c), cl in tbl.get_celld().items():
        cl.set_edgecolor(GRID)
        cl.set_facecolor(SURFACE)
        cl.get_text().set_color(INK)
        if r == 0:
            cl.get_text().set_fontweight("bold")
            cl.set_facecolor("#f1f0ec")
    ax.set_title(
        "HEA at matched ERC, 0 ms ASR delay, full test set",
        loc="left",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(
        os.path.join(OUT_DIR, "tlm_vs_audio_hea_table.png"),
        facecolor=SURFACE,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    # 3-4. decomposition
    dec = {
        "timer": matched_rows(_timer("test1000")),
        "A": matched_rows(_table("d0_nowords_noctx", "test1000")),
        "B": matched_rows(_table("d0_nowords", "test1000")),
        "full": tlm[0],
        "audio": audio,
    }
    labels = {
        "timer": "Fixed timer (rule, no model)",
        "A": "A: ticks only (learned prior)",
        "B": "B: + dialogue context",
        "full": "Full T-LM: + current words",
        "audio": "Audio EPA",
    }
    colors = {
        "timer": MUTED,
        "A": BLUE_PALE,
        "B": BLUE_LIGHT,
        "full": BLUE,
        "audio": GRAY_DARK,
    }
    names = ["timer", "A", "B", "full", "audio"]
    w = 0.16
    fig, ax = new_figure(figsize=(9.6, 4.4), dpi=200)
    style_axes(ax)
    for i, n in enumerate(names):
        xs = [g + (i - 2) * w for g in range(len(ERC_TARGETS))]
        ys = [dec[n][e]["HEA"] for e in ERC_TARGETS]
        ax.bar(xs, ys, width=w - 0.02, color=colors[n], label=labels[n], zorder=3)
        for x, y in zip(xs, ys):
            ax.text(
                x, y + 0.8, f"{y:.0f}", ha="center", va="bottom", fontsize=8, color=INK
            )
    ax.set_xticks(range(len(ERC_TARGETS)))
    ax.set_xticklabels([f"ERC ≈ {e}" for e in ERC_TARGETS])
    percent_axis(ax, 0, 65, 10)
    ax.set_ylabel("HEA at matched ERC")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    ax.set_title(
        f"Where the text model's score comes from (h = {REPORT_HORIZON_MS} ms, 0 ms delay, full test set)",
        loc="left",
        color=INK,
        fontsize=12,
        pad=10,
    )
    print("wrote", save(fig, os.path.join(OUT_DIR, "tlm_decomposition_bars.png")))
    e = WATERFALL_ERC
    steps = [
        ("A: ticks only\n(elapsed time)", dec["A"][e]["HEA"]),
        ("+ dialogue\ncontext", dec["B"][e]["HEA"] - dec["A"][e]["HEA"]),
        ("+ current-turn\nwords", dec["full"][e]["HEA"] - dec["B"][e]["HEA"]),
    ]
    fig, ax = new_figure(figsize=(7.6, 4.4), dpi=200)
    style_axes(ax)
    base = 0
    for i, (lab, v) in enumerate(steps):
        ax.bar(
            i,
            v,
            bottom=base,
            width=0.55,
            color=[BLUE_PALE, BLUE_LIGHT, BLUE][i],
            zorder=3,
        )
        ax.text(
            i,
            base + v + 0.8,
            (f"{v:+.1f}" if i else f"{v:.1f}"),
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
            fontweight="bold",
        )
        base += v
    ax.bar(3, base, width=0.55, color=BLUE, zorder=3)
    ax.text(
        3,
        base + 0.8,
        f"{base:.1f}",
        ha="center",
        va="bottom",
        fontsize=10,
        color=INK,
        fontweight="bold",
    )
    for n, ls, va, dy in (
        ("timer", (0, (5, 4)), "bottom", 0.5),
        ("audio", (0, (1, 2)), "top", -0.5),
    ):
        y = dec[n][e]["HEA"]
        ax.axhline(y, color=colors[n], lw=1.8, ls=ls, zorder=2)
        ax.text(
            -0.42,
            y + dy,
            f"{labels[n].split(' (')[0]} {y:.1f}",
            ha="left",
            va=va,
            fontsize=9,
            color=colors[n],
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5),
        )
    ax.set_xticks(range(4))
    ax.set_xticklabels([s[0] for s in steps] + ["Full T-LM"], fontsize=9.5)
    percent_axis(ax, 0, 65, 10)
    ax.set_ylabel("HEA at matched ERC ≈ 25")
    ax.set_title(
        f"What each input adds (h = {REPORT_HORIZON_MS} ms, 0 ms delay, full test set)",
        loc="left",
        color=INK,
        fontsize=12,
        pad=10,
    )
    print("wrote", save(fig, os.path.join(OUT_DIR, "tlm_decomposition_waterfall.png")))


# ----------------------------------------------------------------------------- worked example
def example():
    from src.tlm.data import B_MAX, B_NONE, DT, build_turn_events

    words = [
        ("i", 240),
        ("would", 400),
        ("like", 560),
        ("to", 640),
        ("book", 880),
        ("a", 960),
        ("table", 1280),
        ("for", 1760),
        ("two", 1920),
        ("tonight", 2400),
    ]
    f0, fl = 0, 29  # VAD turn = frames 0..29 (0 - 2400 ms)
    bucket_str = lambda b: (
        "none" if b == B_NONE else (f"{80 * b}ms" + ("+" if b == B_MAX else ""))
    )
    L = [
        "# T-LM input stream for one user turn, from src.tlm.data.build_turn_events (src/experiments/exp2_tlm.py --stages example)",
        f"# words (ASR EndTime): {', '.join(f'{w} {e}' for w, e in words)}; VAD turn = frames {f0}..{fl} (0 - {80 * (fl + 1)} ms)",
        "# A word arrives in the first frame whose end >= EndTime + delay and carries bucket(frame end - EndTime) = its lateness;",
        "# a frame without a word emits <tick> carrying bucket(frame end - EndTime of the newest received word).",
        f"# Label y = 1 in the last {REPORT_HORIZON_MS // 80} frames of the turn (h = {REPORT_HORIZON_MS} ms).  Bucket = floor(staleness / 80 ms), capped at 40.",
    ]
    for delay in EXAMPLE_DELAYS:
        events, n_words = build_turn_events(
            words, f0, fl, delay, h_frames=REPORT_HORIZON_MS // 80
        )
        L += [
            "",
            f"## ASR delay {delay} ms: {n_words} of {len(words)} words arrive before the turn ends",
            f"{'frame':>5} {'end ms':>7} {'token':>8} {'bucket':>8} {'y':>2}",
        ]
        L += [
            f"{t:5d} {int(round((t + 1) * DT * 1000)):7d} {('<tick>' if kind == 'tick' else w):>8} {bucket_str(b):>8} {y:2d}"
            for kind, w, b, t, y in events
        ]
    open(os.path.join(OUT_DIR, "tick_stream_example.txt"), "w").write(
        "\n".join(L) + "\n"
    )
    print("\n".join(L[:20]), "\n... ->", OUT_DIR + "/tick_stream_example.txt")


if __name__ == "__main__":
    main()
