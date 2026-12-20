"""report_figures — the plots of the final report (docs/reports/final_report)

WHAT      The three data figures of the report, drawn from result files that are already in results/ (no model is run):
            single  accuracy by horizon of the audio model, the text model and the fixed timer (left); the text model
                    at four ASR delays (right)
            fusion  audio, text, late fusion and early fusion by horizon, without and with a 720 ms ASR delay
            asr     when a streaming recogniser's words arrive (left); the text model on the dataset transcript and on
                    the recogniser's words, no retraining (right)
          and one check without a figure:
            layers  early fusion with the audio at the input or at the middle block: development-set and test accuracy per
                    cell, to show that the block of each horizon is the one the development set picks
HOW       "Accuracy" = HEA at ERC = ERC_TARGET.  single / asr read HEA at exactly the target (hea_at_erc, linear between
          the two sweep rows around it); fusion takes the values of exp7's headline table (the sweep row closest to the
          target).  Every figure gets a .txt with the plotted numbers; `single` also lists the text model's input
          build-up (clock tokens only / + dialogue context / + the words of the current turn).
REQUIRES  results/horizons/epa_metrics_{audio_matched,tlm,timer}_h<H>_test984.txt        (exp4)
          results/tlm/h<H>/epa_metrics_tlm_d<D>_test1000_h<H>.txt and the two ablations   (src/train/tlm.py evaluate)
          results/fusion_depth_r2/summary_headline_by_horizon.txt                        (exp7 --set "ROUND='r2'" --stages headline)
          results/streaming_asr_nemo_fc80/test984/{word_delays.csv, tlm_on_real_stream_seeds.txt}   (exp8, ENGINE='nemo_fc80')
          results/fusion_depth_r2/cells/h<H>_d<D>/run_f3c_L{0,6}_e15_s<seed>.json          (exp7 early / epochs: run records)
MODELS    none.
OUTPUTS   docs/reports/final_report/figures/{single_models,fusion,streaming_asr}.{pdf,txt}, figures/layer_choice.txt
RUN       python src/experiments/report_figures.py                                       (seconds on a laptop)
"""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.common.experiment import settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["single", "fusion", "asr", "layers"]
ERC_TARGET = 15  # wasted-compute budget (ERC, %) of every figure
WIDE_HORIZONS = [240, 320, 480, 640, 960, 1280, 1600]  # ms, single: horizons of the audio-vs-text figure
DELAYS_MS = [0, 480, 960, 1920]  # single: ASR delays of the right panel (a text model exists for each, src/train/tlm.py)
BUILDUP_HORIZONS = [240, 480, 960, 1600]  # single: horizons of the input build-up listed in the txt (the ablations' horizons)
FUSION_SYSTEMS = [("audio", "audio"), ("tlm", "text"), ("F1", "late fusion"), ("F3c_best", "early fusion")]  # fusion: (key of
# exp7's headline table, name in the figure)
FUSION_DELAYS = [0, 720]  # fusion: one panel per ASR delay
ASR_TABLE_MODEL = "d240"  # asr: the constant-delay text model next to the recogniser's measured delay (exp8 _PRESETS["ENGINE"])
HIST_RANGE_MS = (-800, 1600)  # asr: range of the arrival histogram (80 ms bins; the few words outside are left out of the plot)

LAYER_RUNS = "results/fusion_depth_r2/cells/h{h}_d{d}/run_f3c_L{L}_e15_s*.json"  # layers: the early-fusion run records (codec features,
# audio at block L, all seeds)
LAYER_CELLS = [(h, d) for d in (0, 720) for h in (240, 320, 480, 640)]  # layers: (horizon, ASR delay) cells

HORIZONS_DIR = "results/horizons"
TLM_DIR = "results/tlm"
HEADLINE_TABLE = "results/fusion_depth_r2/summary_headline_by_horizon.txt"
ASR_DIR = "results/streaming_asr_nemo_fc80/test984"
OUT_DIR = "docs/reports/final_report/figures"
# ==================================================================================

AUDIO, TEXT, LATE, EARLY, TIMER = "#eb6834", "#2a78d6", "#1baf7a", "#0b0b0b", "#8a8984"  # one colour per system in every figure
TEXT_RAMP = ["#184f95", "#2a78d6", "#6fa3e0", "#a9c8ee"]  # the text model from no delay (dark) to the longest delay (light)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
WIDTH_IN = 5.5  # the report's text width: figures are drawn at their printed size


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                         "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    return plt


def _axes(ax, horizons=None):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if horizons:
        ax.set_xscale("log")
        ax.set_xticks(horizons, [str(h) for h in horizons])
        ax.minorticks_off()
        ax.set_xlabel("horizon (ms)")


def _save(fig, name, lines):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(f"{OUT_DIR}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    open(f"{OUT_DIR}/{name}.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("->", f"{OUT_DIR}/{name}.pdf")


def _row(name, values, width=34):
    return f"{name:{width}s} | " + " | ".join(f"{v:5.1f}" for v in values)


def single():
    from src.common.metrics import hea_at_erc, read_table
    plt = _plt()

    def hea(path):
        return hea_at_erc(read_table(path), ERC_TARGET)

    wide = {s: [hea(f"{HORIZONS_DIR}/epa_metrics_{s}_h{h}_test984.txt") for h in WIDE_HORIZONS] for s in ("audio_matched", "tlm", "timer")}
    delay = {d: [hea(f"{TLM_DIR}/h{h}/epa_metrics_tlm_d{d}_test1000_h{h}.txt") for h in WIDE_HORIZONS] for d in DELAYS_MS}
    build = {tag: [hea(f"{TLM_DIR}/h{h}/epa_metrics_tlm_{tag}_test1000_h{h}.txt") for h in BUILDUP_HORIZONS]
             for tag in ("d0_nowords_noctx", "d0_nowords", "d0")}

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 1.65), sharey=True)
    a.plot(WIDE_HORIZONS, wide["audio_matched"], color=AUDIO, marker="o", ms=3.5, lw=1.4, label="audio")
    a.plot(WIDE_HORIZONS, wide["tlm"], color=TEXT, marker="s", ms=3.3, lw=1.4, label="text")
    a.plot(WIDE_HORIZONS, wide["timer"], color=TIMER, ls="--", lw=1.1, label="fixed timer")
    a.set_ylabel("accuracy (%)")
    a.legend(frameon=False, loc="upper right")
    for d, c in zip(DELAYS_MS, TEXT_RAMP):
        b.plot(WIDE_HORIZONS, delay[d], color=c, marker="s", ms=3.3, lw=1.4, label="no delay" if d == 0 else f"{d} ms")
    b.legend(frameon=False, loc="upper right")
    a.set_title("audio and text, no ASR delay", color=INK)
    b.set_title("text under ASR delay", color=INK)
    for ax in (a, b):
        _axes(ax, WIDE_HORIZONS)
        ax.tick_params(axis="x", labelsize=6.5)
    fig.subplots_adjust(wspace=0.06)

    lines = [f"# single_models.pdf: HEA (%) at exactly ERC {ERC_TARGET} (hea_at_erc), one model per horizon, one seed.",
             "# left: exp4's sweeps, 984 test dialogues / 15166 user turns; audio = the head of the horizon of our 10-head audio model,",
             "# text = the text model trained for the horizon at 0 ms ASR delay, timer = the fixed rule (exp3).",
             "# right and build-up: the text models' own sweeps, 1000 test dialogues / 15335 user turns.",
             "# src/experiments/report_figures.py --stages single", "",
             _row("horizon (ms)", WIDE_HORIZONS), _row("audio", wide["audio_matched"]), _row("text, no ASR delay", wide["tlm"]),
             _row("fixed timer", wide["timer"]), ""]
    lines += [_row(f"text, ASR delay {d} ms", delay[d]) for d in DELAYS_MS]
    lines += ["", "## what the text model reads (no ASR delay)", _row("horizon (ms)", BUILDUP_HORIZONS),
              _row("clock tokens only", build["d0_nowords_noctx"]), _row("+ dialogue context", build["d0_nowords"]),
              _row("+ words of the current turn", build["d0"])]
    _save(fig, "single_models", lines)


def _headline():
    """{(system key, delay, ERC target): [HEA per horizon]}, horizons: exp7's headline table."""
    out, horizons = {}, None
    for line in open(HEADLINE_TABLE):
        cells = [c.strip() for c in line.split("|")]
        if line.startswith("system"):
            horizons = [int(c[1:]) for c in cells[3:-1]]
        elif not line.startswith("#") and len(cells) > 4:
            out[(cells[0], int(cells[1]), int(cells[2]))] = [float(c) for c in cells[3:-1]]
    return out, horizons


def fusion():
    plt = _plt()
    table, horizons = _headline()
    style = {"audio": (AUDIO, "o", 1.2), "tlm": (TEXT, "s", 1.2), "F1": (LATE, "^", 1.5), "F3c_best": (EARLY, "D", 1.7)}
    fig, axes = plt.subplots(1, len(FUSION_DELAYS), figsize=(WIDTH_IN, 1.65), sharey=True)
    lines = [f"# fusion.pdf: HEA (%) at ERC ~ {ERC_TARGET} (closest sweep row), 984 test dialogues; fusion rows: mean of 3 seeds.",
             f"# Values of {HEADLINE_TABLE} (early fusion: codec features, audio at the input at 240 / 320 ms, at block 6 at 480 / 640 ms).",
             "# src/experiments/report_figures.py --stages fusion", ""]
    for ax, d in zip(axes, FUSION_DELAYS):
        lines.append(_row(f"ASR delay {d} ms, horizon (ms)", horizons))
        for key, name in FUSION_SYSTEMS:
            y = table[(key, d, ERC_TARGET)]
            c, m, lw = style[key]
            ax.plot(horizons, y, color=c, marker=m, ms=3.6, lw=lw, label=name)
            lines.append(_row(name, y))
        lines.append("")
        ax.set_title("no ASR delay" if d == 0 else f"ASR delay {d} ms", color=INK)
        _axes(ax, horizons)
    axes[0].set_ylabel("accuracy (%)")
    axes[-1].legend(frameon=False, loc="upper right")
    fig.subplots_adjust(wspace=0.06)
    _save(fig, "fusion", lines)


def _seed_rows():
    """{row label: ([mean per horizon], [sd per horizon])} of ASR_TABLE_MODEL at ERC_TARGET in exp8's seeds table, and under
    "difference" the table's own "last line minus first" row: ([difference of the means], [(smallest, largest) over the seed pairs])."""
    out, last = {}, None
    for line in open(f"{ASR_DIR}/tlm_on_real_stream_seeds.txt"):
        m = re.match(rf"\s*{ERC_TARGET}\s+{ASR_TABLE_MODEL}\s+(.*?)\s*\|(.*)", line)
        cells = re.findall(r"([\d.]+) \(([\d.]+)\)", m[2]) if m else []
        if cells:  # the "mean (sd)" block; the table repeats the rows with the per-seed values further down
            out[m[1]] = ([float(a) for a, _ in cells], [float(b) for _, b in cells])
            last = m[1]
        elif last and "last line minus first" in line and "difference" not in out:
            d = re.findall(r"([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]", line)
            out["difference"] = ([float(a) for a, _, _ in d], [(float(b), float(c)) for _, b, c in d])
    return out


def asr():
    import csv
    import numpy as np
    plt = _plt()
    delays = np.array([float(r["delay_end_ms"]) for r in csv.DictReader(open(f"{ASR_DIR}/word_delays.csv"))])
    rows = _seed_rows()
    ref, ref_sd = rows["dataset words, constant delay (reference)"]
    live, live_sd = rows["recogniser words, measured arrival"]
    horizons = [240, 320, 480, 640]

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 1.55))
    lo, hi = HIST_RANGE_MS
    inside = delays[(delays >= lo) & (delays < hi)]
    a.hist(inside, bins=np.arange(lo, hi + 1, 80), weights=np.full(len(inside), 100.0 / len(delays)), color=TEXT, lw=0)
    a.set_ylim(0, a.get_ylim()[1] * 1.18)
    a.axvline(np.median(delays), color=INK, lw=0.8, ls="--")
    a.text(np.median(delays) + 50, a.get_ylim()[1] * 0.97, f"median {np.median(delays):.0f} ms", color=INK, fontsize=7, va="top")
    a.set_xlabel("arrival after the word's end (ms)")
    a.set_ylabel("words (%)")
    _axes(a)
    b.errorbar(horizons, ref, yerr=ref_sd, color=TEXT, marker="s", ms=3.3, lw=1.4, capsize=1.5, label="dataset transcript")
    b.errorbar(horizons, live, yerr=live_sd, color=INK, marker="o", ms=3.3, lw=1.2, ls="--", capsize=1.5, mfc="white", label="streaming ASR")
    b.set_ylabel("accuracy (%)")
    b.legend(frameon=False, loc="upper right")
    _axes(b, horizons)
    fig.subplots_adjust(wspace=0.28)

    q = np.percentile(delays, [5, 25, 50, 75, 95])
    lines = [f"# streaming_asr.pdf, {ASR_DIR}.  left: arrival of a recognised word minus the END of the same word in the dataset transcript",
             f"# (word_delays.csv, {len(delays)} matched words; {100 * (1 - len(inside) / len(delays)):.1f} % lie outside the plotted range {lo}..{hi} ms).",
             f"# right: the text model trained at a constant {ASR_TABLE_MODEL[1:]} ms delay, no retraining: HEA (%) at exactly ERC {ERC_TARGET},",
             "# mean (sd) of 3 training seeds (tlm_on_real_stream_seeds.txt), 984 test dialogues.",
             "# src/experiments/report_figures.py --stages asr", "",
             "arrival - word end (ms): 5 % / 25 % / median / 75 % / 95 % = " + " / ".join(f"{v:.0f}" for v in q), "",
             _row("horizon (ms)", horizons), _row("dataset transcript", ref), _row("  sd over seeds", ref_sd),
             _row("streaming ASR", live), _row("  sd over seeds", live_sd), _row("difference of the means", rows["difference"][0]),
             "  smallest .. largest over the 9 seed pairs  | " + " | ".join(f"{lo_:+.1f} .. {hi_:+.1f}" for lo_, hi_ in rows["difference"][1])]
    _save(fig, "streaming_asr", lines)


def layers():
    import glob
    import json
    import statistics
    lines = ["# layer_choice.txt: early fusion (codec features) with the audio added at the input (block 0) or at the middle (block 6) of GPT-2.",
             f"# dev = accuracy on the development set at the selected checkpoint (HEA at ERC {ERC_TARGET}), test = HEA at ERC ~ {ERC_TARGET} on the 984 test",
             "# dialogues; mean over the seeds found.  The block with the higher dev accuracy is the one a development-set choice would take.",
             "# src/experiments/report_figures.py --stages layers", "",
             "horizon | delay | input: seeds  dev  test | middle: seeds  dev  test | dev picks"]
    for h, d in LAYER_CELLS:
        cell = []
        for L in (0, 6):
            runs = [json.load(open(f)) for f in sorted(glob.glob(LAYER_RUNS.format(h=h, d=d, L=L)))]
            best = [max(r["history"], key=lambda e: e["crit"]) for r in runs]  # the selected checkpoint: best dev criterion
            cell.append((len(runs), statistics.mean(b["hea_at"][str(ERC_TARGET)] for b in best),
                         statistics.mean(r["test"][str(ERC_TARGET)]["HEA"] for r in runs)))
        (n0, dev0, te0), (n6, dev6, te6) = cell
        lines.append(f"{h:7d} | {d:5d} | {n0:12d} {dev0:5.1f} {te0:5.1f} | {n6:13d} {dev6:5.1f} {te6:5.1f} | {'input' if dev0 > dev6 else 'middle'}")
    os.makedirs(OUT_DIR, exist_ok=True)
    open(f"{OUT_DIR}/layer_choice.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    stages, _ = settings(globals(), __doc__)
    if stage("single", stages):
        single()
    if stage("fusion", stages):
        fusion()
    if stage("asr", stages):
        asr()
    if stage("layers", stages):
        layers()


if __name__ == "__main__":
    main()
