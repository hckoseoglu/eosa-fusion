"""exp5 — Late fusion of the audio EPA model and the T-LM

WHAT      A logistic-regression head over [audio logit, T-LM logit, their product] per 80 ms frame (3 weights +
          bias, both base models frozen), fitted for every (horizon, ASR delay) cell on the SpokenWOZ train split
          and scored on the test set; "audio only" and "T-LM only" are re-scored through the same sweep.
HOW       audio_traindev: the audio EPA model over the 4,700 train/dev dialogues (in chunks, for disk); its
          train/dev turn bounds are also the frame grid of exp2's "traindev" stage (each T-LM over the same
          dialogues) -> heads: per eval set, per delay, per horizon x metric filter: fit on TRAIN_IDS, val AUC on
          DEV_IDS, sweep on the eval set -> tables (h = 960 by delay; horizon x delay matrices) -> figures.
REQUIRES  exp1 (audio dumps of the test set, data/dump_full/...), exp2 (one T-LM per (h, d) cell with its
          test1000 + traindev probabilities = output/tlm/h<H>/d<D>/merged_frame_probs.pt), the train/dev audio
          (src/setup/prepare_spokenwoz.py --train-audio).  audio_traindev needs a GPU (~2.5 h on an A40) and ~40 GB
          of free disk; heads run on a CPU (~5 min for h = 960 only; the full 10 x 7 x 2 sweep took ~12 h on a laptop
          for the 984-dialogue set and 12 min for the pinned 50 — submit src/hpc/exp5_heads.sbatch instead).
MODELS    audio: the matched audio model of src/train/audio.py (run fcall, the head trained for the cell's horizon;
          AUDIO_DUMPS can point back to the released h = 960 checkpoint); text: the T-LM of src/train/tlm.py
          trained at the cell's (h, d).  Head: sklearn
          LogisticRegression (C = HEAD_C).
OUTPUTS   output/audio_dump/traindev_slim/, data/dump_traindev_meta/processed_test.json   (audio_traindev)
          output/fusion/<set>/d<D>_h<H>_min<MT>/                                          (heads, per cell)
          results/audio/epa_metrics_audio_{train,dev}_h960.*       audio on the head's training data (sanity)
          results/fusion/h960_<set>/{epa_metrics_*, summary_d*.json, table.txt}            h = 960, by delay
          results/fusion/horizons_<set>/{cells/, table.txt}                                horizons x delays
          results/fusion/fusion_summary_test1000.txt, fusion_h960_by_delay.png, fusion_gain_by_horizon.png,
          fusion_hea_by_horizon_d0.png, fusion_by_delay_h<H>.png                           (figures, full test set)
RUN       python src/experiments/exp5_fusion.py --stages heads,tables,figures               (laptop, after the cluster stages)
          python src/experiments/exp5_fusion.py --stages heads --set "HORIZONS=[960]" --set "EVAL_SETS={'test1000': None}"
          Cluster: sbatch src/hpc/exp5_audio_traindev.sbatch ; (exp2 cells) ; sbatch src/hpc/exp5_heads.sbatch
"""

import glob
import json
import math
import os
import shutil
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.common.experiment import run, settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["audio_traindev", "heads", "tables", "figures"]
DELAYS_MS = [
    0,
    240,
    480,
    720,
    960,
    1440,
    1920,
]  # constant ASR delays of the T-LMs (exp2); one head per (horizon, delay) cell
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
]  # ms; the T-LM of each cell is trained for its horizon, the audio checkpoint for 960 only
FILTERS = (
    "paper",
    "repo",
)  # metric filter per cell: turns longer than h ("paper") and turns >= 1 s ("repo")
EVAL_SETS = {
    "test1000": None,  # the reported one: every test dialogue with an audio dump (984)
    "pinned50": "results/selected_50_dialogues.txt",
}  # the 50-dialogue subset;  value = id list file, None = all test dialogues
TRAIN_IDS, DEV_IDS = (
    "results/fusion/train_ids.txt",
    "results/fusion/dev_ids.txt",
)  # SpokenWOZ train split (4,200) / dev split (500)
HEAD_C = 1e4  # inverse L2 strength of the logistic head (effectively unregularised)
ERC_TARGETS = (25, 20, 10)  # for the summaries / figures (tables also print 30, 15, 5)
AUDIO_HORIZON_MS = 960  # the audio checkpoint's horizon (the only released one): names the h960_* result dirs (per-delay table)
TRAIN_MIN_TURN_S = 2.0  # the head is fitted on frames of user turns at least this long (EPA masks turns < 2 s)
TABLE_ERC_TARGETS = (33, 25, 15)  # ERC budgets of the horizons x delays tables (33 = the paper's Table 1 budget)
FIGURE_GAIN_ERCS = (15, 25)  # panels of the gain-by-horizon figure
FIGURE_HORIZON_ERCS = (25, 20, 10)  # panels of the HEA-by-horizon figure (0 ms delay)
FIGURE_DELAY_ERCS = (20, 15, 10)  # panels of the per-horizon HEA-vs-delay figures
FIGURE_MIN_HORIZON = 320  # horizon figures start here (240 ms is only drawn in its own HEA-vs-delay figure)
FIGURE_SET = "test1000"  # eval set the figures are drawn from
FIGURE_DELAYS = (0, 720, 1920)  # delays shown in the gain-by-horizon figure
FIGURE_SHORT_HORIZONS = (240, 320, 640)  # per-horizon "HEA vs delay" figures
AUDIO_DUMPS = [
    "output/audio_train/dump_fcall_test1000_h{h}_slim",
    "output/audio_train/dump_fcall_traindev_h{h}_slim",
    "output/audio_train/dump_fcall_test50_h{h}_slim",
]  # the audio input of every cell, {h} = the cell's horizon: the matched audio model (src/train/audio.py, run fcall, the
# head trained for h; since 7 Nov 2026).  The released h = 960 checkpoint at every horizon (exp1 + audio_traindev
# dumps, the setup until then; its tables are kept as *_released960.txt): ["output/audio_dump/full_slim",
# "output/audio_dump/traindev_slim", "output/audio_dump/test50_slim"]
AUDIO_LABEL = "the matched audio model (src/train/audio.py fcall, head trained for h)"  # names the audio input in tables/figures
TLM_PROBS = "output/tlm/h{h}/d{d}/merged_frame_probs.pt"  # train/tlm "traindev": test + train/dev probabilities of the T-LM trained at (h, d)
TLM_VARIANT = "constant"  # "constant": the T-LM trained at the cell's (h, d) (the paper's default); "mixed": the mixed-delay T-LM of h
# (one model per horizon, never told the latency) scored at d -> TLM_PROBS, OUT_DIR, CELL_DIR and the labels switch to the
# *_mixed variants below, so both sets of tables exist side by side
MIXED = dict(TLM_PROBS="output/tlm/h{h}/dmix/merged_frame_probs_d{d}.pt", OUT_DIR="results/fusion_mixed",
             CELL_DIR="output/fusion_mixed", TLM_LABEL="the mixed-delay T-LM of h (train_mixed) scored at d")
TLM_LABEL = "the T-LM trained at the cell's (h, d)"  # names the text input in tables / figures
CELL_DIR = "output/fusion"  # per-cell head outputs (sweeps, summaries) before they are copied into OUT_DIR
DEVICE = "auto"  # for the two GPU stages
CHUNK = 400  # dialogues per chunk of the train/dev audio run (disk quota)
EPA_CHECKPOINT = "viks66/endpoint-anticipation"
OUT_DIR = "results/fusion"
# ==================================================================================

PY = sys.executable
TRAINDEV_JSON = "data/SpokenWOZ_full/text_5700_train_dev/data.json"
TEST_JSON = "data/SpokenWOZ_full/text_5700_test/data.json"
TRAINDEV_META = "data/dump_traindev_meta"


def eval_ids_file(set_name, ids):
    """The id-list file of an eval set; for None (all test dialogues) it is written from the test transcripts."""
    if ids:
        return ids
    path = f"output/fusion/{set_name}_ids.txt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(sorted(json.load(open(TEST_JSON)))) + "\n")
    return path


def main():
    stages, _ = settings(globals(), __doc__)
    if TLM_VARIANT == "mixed":
        globals().update(MIXED)
    elif TLM_VARIANT != "constant":
        sys.exit(f"TLM_VARIANT must be 'constant' or 'mixed', not {TLM_VARIANT!r}")
    os.makedirs(OUT_DIR, exist_ok=True)
    if stage("audio_traindev", stages):
        audio_traindev()
    if stage("heads", stages):
        heads()
    if stage("tables", stages):
        tables()
    if stage("figures", stages):
        figures()


# ----------------------------------------------------------------------------- GPU stages
def audio_traindev():
    """The authors' pipeline over the train/dev dialogues, fed through its 'test' mode in chunks: data/SpokenWOZ_traindev/
    links the train/dev wavs as audio_5700_test and holds the current chunk as text_5700_test/data.json.  Every
    dialogue is processed independently, so chunking changes no output; resumable (done_c<i> marks).
    """
    import torch
    from src.common.dumps import slim_dump

    tdir = "data/SpokenWOZ_traindev"
    os.makedirs(f"{tdir}/text_5700_test", exist_ok=True)
    os.makedirs(TRAINDEV_META, exist_ok=True)
    os.makedirs("output/audio_dump/traindev_slim", exist_ok=True)
    for link, target in (
        (f"{tdir}/audio_5700_test", "../SpokenWOZ_full/audio_5700_train_dev"),
        (f"{tdir}/text_5700_train_dev", "../SpokenWOZ_full/text_5700_train_dev"),
    ):
        if not os.path.lexists(link):
            os.symlink(target, link)
    run(
        f"{PY} src/setup/setup_epa_checkpoint.py --name epa_h{AUDIO_HORIZON_MS}_traindev --data_config configs/epa/data_traindev.yaml --repo {EPA_CHECKPOINT}"
    )
    full = json.load(open(TRAINDEV_JSON))
    ids = sorted(full)
    n_chunks = math.ceil(len(ids) / CHUNK)
    print(f"{len(ids)} train/dev dialogues, {n_chunks} chunks of {CHUNK}")
    for c in range(n_chunks):
        if os.path.exists(f"{TRAINDEV_META}/done_c{c}"):
            print(f"chunk {c} done earlier, skipping")
            continue
        shutil.rmtree("data/dump_traindev", ignore_errors=True)
        shutil.rmtree("output/audio_dump/traindev", ignore_errors=True)
        os.makedirs("data/dump_traindev/spokenwoz", exist_ok=True)
        for m in (
            "train",
            "val",
        ):  # preprocess_spokenwoz also writes train/val; empty stubs skip them
            open(f"data/dump_traindev/spokenwoz/preprocessed_{m}.json", "w").write("{}")
        chunk = ids[c * CHUNK : (c + 1) * CHUNK]
        json.dump(
            {k: full[k] for k in chunk}, open(f"{tdir}/text_5700_test/data.json", "w")
        )
        run(
            f"{PY} run.py --config configs/epa/infer_traindev.yaml --infer epa_h{AUDIO_HORIZON_MS}_traindev --device {DEVICE}",
            log=f"output/exp5_traindev_c{c}.log",
        )
        print(
            f"chunk {c}: {slim_dump('output/audio_dump/traindev', 'output/audio_dump/traindev_slim')} dialogues slimmed"
        )
        shutil.copy(
            "data/dump_traindev/spokenwoz/processed_test.json",
            f"{TRAINDEV_META}/processed_test_c{c}.json",
        )
        shutil.rmtree("data/dump_traindev")
        shutil.rmtree("output/audio_dump/traindev")
        open(f"{TRAINDEV_META}/done_c{c}", "w").close()
    merged = {}
    for f in sorted(glob.glob(f"{TRAINDEV_META}/processed_test_c*.json")):
        d = json.load(open(f))
        assert not set(d) & set(merged)
        merged.update(d)
    json.dump(merged, open(f"{TRAINDEV_META}/processed_test.json", "w"))
    print(
        f"processed dialogues: {len(merged)}; slim dumps: {len(os.listdir('output/audio_dump/traindev_slim'))}"
    )
    from src.common.dumps import load_dump
    from src.common.metrics import sweep, write_table
    from src.common.paths import read_ids

    for name, ids_file in (("train", TRAIN_IDS), ("dev", DEV_IDS)):
        probs, al = load_dump(
            "output/audio_dump/traindev_slim", set(read_ids(ids_file))
        )
        n, nt, rows = sweep(probs, al, AUDIO_HORIZON_MS)
        write_table(
            f"results/audio/epa_metrics_audio_{name}_h{AUDIO_HORIZON_MS}",
            f"audio_epa_h{AUDIO_HORIZON_MS}_{name}",
            n,
            nt,
            rows,
        )
        print(f"audio on {name}: {n} dialogues / {nt} turns")


# ----------------------------------------------------------------------------- heads (CPU)
def cells():
    for h in HORIZONS:
        for flt in FILTERS:
            yield h, (h / 1000.0 if flt == "paper" else 1.0)


def heads():
    from src.common.dumps import ensure_slim
    from src.fusion.head import cell_tag, fit_and_score

    audio_by_h = {h: [d for d in (ensure_slim(p.format(h=h)) for p in AUDIO_DUMPS) if d] for h in HORIZONS}
    for h, dirs in audio_by_h.items():
        assert len(dirs) == len(AUDIO_DUMPS), f"h = {h}: audio dumps missing: {[p.format(h=h) for p in AUDIO_DUMPS]}"
    print("audio dumps:", audio_by_h[HORIZONS[0]], "...")
    for set_name, ids in EVAL_SETS.items():
        ids = eval_ids_file(set_name, ids)
        h960 = f"{OUT_DIR}/h{AUDIO_HORIZON_MS}_{set_name}"
        hz = f"{OUT_DIR}/horizons_{set_name}/cells"
        os.makedirs(h960, exist_ok=True)
        os.makedirs(hz, exist_ok=True)
        for d in DELAYS_MS:
            for h, mt in cells():
                out = f"{CELL_DIR}/{set_name}/d{d}_h{h}_min{mt:g}"
                s = fit_and_score(
                    d,
                    TLM_PROBS.format(d=d, h=h),
                    audio_by_h[h],
                    TRAIN_IDS,
                    DEV_IDS,
                    ids,
                    out,
                    h, int(round(TRAIN_MIN_TURN_S * 12.5)), mt, HEAD_C, quiet=True,
                )
                f = s["fusion"]["25"]
                print(
                    f"{set_name} d={d:4d} h={h:4d} min={mt:g}: fusion HEA {f['HEA']} (ERC {f['ERC']}) | audio {s['audio_only']['25']['HEA']} | T-LM {s['tlm_only']['25']['HEA']}",
                    flush=True,
                )
                for name in ("fusion", "audio_only", "tlm_only"):
                    for ext in ("txt", "json"):
                        src = f"{out}/epa_metrics_{cell_tag(d, name, h, mt)}_h{h}.{ext}"
                        shutil.copy(src, hz)
                        if h == AUDIO_HORIZON_MS and mt == 1.0:
                            shutil.copy(src, h960)
                shutil.copy(
                    f"{out}/summary.json", f"{hz}/summary_d{d}_h{h}_min{mt:g}.json"
                )
                if h == AUDIO_HORIZON_MS and mt == 1.0:
                    shutil.copy(f"{out}/summary.json", f"{h960}/summary_d{d}.json")


# ----------------------------------------------------------------------------- tables
def _rows(path):
    return json.load(open(path))["rows"] if os.path.exists(path) else None


def tables():
    from src.common.metrics import matched_header, matched_line
    from src.fusion.head import cell_tag

    heads_note = f"Heads trained on the SpokenWOZ train split (4,200; val = dev split, 500); head C = {HEAD_C:g}. Text input: {TLM_LABEL}."
    for set_name in EVAL_SETS:
        h960 = f"{OUT_DIR}/h{AUDIO_HORIZON_MS}_{set_name}"
        if os.path.isdir(h960):
            L = [
                f"# Fusion (logistic head: audio logit + T-LM logit + product) vs its inputs, eval set '{set_name}', h = {AUDIO_HORIZON_MS} ms.",
                f"# {heads_note} T-LM at delay d = the model trained for h = {AUDIO_HORIZON_MS} at d, stream built at d; audio = {AUDIO_LABEL}, no delay.",
                "# Per ERC target: thr MRA PAR HEA (ERC reached). PAR is a cost.  src/experiments/exp5_fusion.py --stages tables",
                matched_header(34),
            ]
            for d in DELAYS_MS:
                sp = f"{h960}/summary_d{d}.json"
                if not os.path.exists(sp):
                    continue
                s = json.load(open(sp))
                L.append(
                    f"## delay {d} ms   weights {s['weights']}   val AUC fusion {s['val_auc']['val_fusion']:.4f} audio {s['val_auc']['val_audio']:.4f} tlm {s['val_auc']['val_tlm']:.4f}"
                )
                for name in ("audio_only", "tlm_only", "fusion"):
                    rows = _rows(f"{h960}/epa_metrics_{cell_tag(d, name, AUDIO_HORIZON_MS)}_h{AUDIO_HORIZON_MS}.json")
                    if rows:
                        L.append(matched_line(f"{name} (d={d})", rows, 34))
            open(f"{h960}/table.txt", "w").write("\n".join(L) + "\n")
            print("wrote", f"{h960}/table.txt")
        hz = f"{OUT_DIR}/horizons_{set_name}"
        if os.path.isdir(f"{hz}/cells"):
            L = [
                f"# Fusion across EPA horizons and ASR delays, eval set '{set_name}'. Inputs: {AUDIO_LABEL} + the T-LM trained at (h, d); head refitted per cell.",
                f"# {heads_note}  Cells: HEA at the matched-ERC row; '*' = |ERC - target| > 2 (not reachable on the threshold grid).  src/experiments/exp5_fusion.py --stages tables",
            ]
            m = lambda rows, t: min(rows, key=lambda r: abs(r["ERC"] - t))
            for flt in FILTERS:
                L.append(
                    f"\n##### metric filter: {'turns longer than h (paper)' if flt == 'paper' else '1 s (repo)'}"
                )
                for t in TABLE_ERC_TARGETS:
                    for name in ("audio_only", "tlm_only", "fusion", "fusion-tlm"):
                        L.append(
                            f"\n## HEA, ERC~{t}: {name}      rows = ASR delay (ms), columns = horizon (ms)"
                        )
                        corner = "d \\ h"
                        L.append(
                            f"{corner:>8s} | " + " | ".join(f"{h:6d}" for h in HORIZONS)
                        )
                        for d in DELAYS_MS:
                            cs = []
                            for h in HORIZONS:
                                mt = h / 1000 if flt == "paper" else 1.0
                                get = lambda n: _rows(
                                    f"{hz}/cells/epa_metrics_{cell_tag(d, n, h, mt)}_h{h}.json"
                                )
                                if name == "fusion-tlm":
                                    rf, rt = get("fusion"), get("tlm_only")
                                    cs.append(
                                        "   n/a"
                                        if rf is None or rt is None
                                        else f"{m(rf, t)['HEA'] - m(rt, t)['HEA']:+6.1f}"
                                    )
                                else:
                                    rr = get(name)
                                    if rr is None:
                                        cs.append("   n/a")
                                        continue
                                    r = m(rr, t)
                                    cs.append(
                                        f"{r['HEA']:5.1f}{'*' if abs(r['ERC'] - t) > 2 else ' '}"
                                    )
                            L.append(f"{d:8d} | " + " | ".join(cs))
            open(f"{hz}/table.txt", "w").write("\n".join(L) + "\n")
            print("wrote", f"{hz}/table.txt")


# ----------------------------------------------------------------------------- figures (eval set FIGURE_SET)
def figures():
    from src.common.metrics import matched_rows
    from src.common.plotting import (
        BLUE,
        BLUE_LIGHT,
        INK,
        MUTED,
        ORANGE,
        SURFACE,
        new_figure,
        percent_axis,
        save,
        style_axes,
    )
    from src.fusion.head import cell_tag

    H960, HOR = f"{OUT_DIR}/h{AUDIO_HORIZON_MS}_{FIGURE_SET}", f"{OUT_DIR}/horizons_{FIGURE_SET}/cells"
    SYS = ("audio_only", "tlm_only", "fusion")
    LINES = (
        ("audio_only", "Audio EPA", MUTED, "s"),
        ("tlm_only", "T-LM", BLUE, "o"),
        ("fusion", "Fusion (audio + T-LM)", ORANGE, "D"),
    )
    h960 = lambda d, name: matched_rows(
        _rows(f"{H960}/epa_metrics_{cell_tag(d, name, AUDIO_HORIZON_MS)}_h{AUDIO_HORIZON_MS}.json"), (25, 20, 15, 10)
    )
    hor = lambda d, h, name: matched_rows(
        _rows(f"{HOR}/epa_metrics_{cell_tag(d, name, h, h / 1000)}_h{h}.json"),
        (25, 20, 15, 10),
    )
    sweep_h = [h for h in HORIZONS if h >= FIGURE_MIN_HORIZON]
    L = [
        f"# Fusion on eval set '{FIGURE_SET}', heads trained on the SpokenWOZ train split.  src/experiments/exp5_fusion.py --stages figures",
        f"# T-LM of each cell trained for its (h, d); audio = {AUDIO_LABEL}.",
        "",
    ]
    # A. h = 960 by delay
    series = {n: [h960(d, n)[25]["HEA"] for d in DELAYS_MS] for n in SYS}
    fig, ax = new_figure(figsize=(7.2, 4.0), dpi=200)
    style_axes(ax)
    ax.plot(
        DELAYS_MS,
        series["fusion"],
        color=ORANGE,
        lw=2,
        marker="o",
        ms=6,
        mec=SURFACE,
        mew=1.5,
        label="Fusion (audio + T-LM)",
        zorder=4,
    )
    ax.plot(
        DELAYS_MS,
        series["tlm_only"],
        color=BLUE,
        lw=2,
        marker="o",
        ms=6,
        mec=SURFACE,
        mew=1.5,
        label="T-LM",
        zorder=3,
    )
    ax.axhline(
        series["audio_only"][0],
        color=MUTED,
        lw=2,
        ls=(0, (5, 4)),
        label="Audio EPA (no delay)",
        zorder=2,
    )
    ax.set_xticks(DELAYS_MS)
    ax.set_xlim(-80, DELAYS_MS[-1] + 80)
    percent_axis(ax, 40, 60, 5)
    ax.set_xlabel("Constant ASR delay (ms)")
    ax.set_ylabel("HEA at matched ERC ≈ 25")
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax.set_title(
        f"h = {AUDIO_HORIZON_MS} ms, eval set {FIGURE_SET}: fusion vs its inputs by ASR delay",
        loc="left",
        color=INK,
        fontsize=12,
        pad=10,
    )
    print("wrote", save(fig, f"{OUT_DIR}/fusion_h{AUDIO_HORIZON_MS}_by_delay.png"))
    L += [
        f"## h = {AUDIO_HORIZON_MS} ms, HEA at matched ERC ~ 25 / 20 / 15 (PAR of T-LM -> fusion at ERC ~ 25)",
        f"{'delay':>6} | {'audio':>6} | {'T-LM':>18} | {'fusion':>18} | {'fusion - T-LM':>16} | PAR",
    ]
    for d in DELAYS_MS:
        a, t, f = (h960(d, n) for n in SYS)
        L.append(
            f"{d:6d} | {a[25]['HEA']:6.1f} | "
            + " ".join(f"{t[e]['HEA']:5.1f}" for e in (25, 20, 15))
            + " | "
            + " ".join(f"{f[e]['HEA']:5.1f}" for e in (25, 20, 15))
            + " | "
            + " ".join(f"{f[e]['HEA'] - t[e]['HEA']:+5.1f}" for e in (25, 20, 15))
            + f" | {t[25]['PAR']:.1f} -> {f[25]['PAR']:.1f}"
        )
    # B. gain by horizon
    colors = {
        FIGURE_DELAYS[0]: BLUE,
        FIGURE_DELAYS[1]: BLUE_LIGHT,
        FIGURE_DELAYS[2]: ORANGE,
    }
    fig, axes = new_figure(1, 2, figsize=(10.5, 4.0), dpi=200, sharey=True)
    for ax, erc in zip(axes, FIGURE_GAIN_ERCS):
        style_axes(ax)
        ax.axhline(0, color=MUTED, lw=1)
        L += [
            "",
            f"## fusion - best single system, HEA at matched ERC ~ {erc}, paper filter (turns > h); '*' = fusion ERC off target by > 2",
            f"{'delay':>6} | " + " | ".join(f"{h:6d}" for h in sweep_h),
        ]
        for d in DELAYS_MS:
            gains, cs = [], []
            for h in sweep_h:
                a, t, f = (hor(d, h, n)[erc] for n in SYS)
                g = f["HEA"] - max(a["HEA"], t["HEA"])
                off = abs(f["ERC"] - erc) > 2
                gains.append(None if off else g)
                cs.append(f"{g:+5.1f}{'*' if off else ' '}")
            L.append(f"{d:6d} | " + " | ".join(cs))
            if d in FIGURE_DELAYS:
                ax.plot(
                    [h for h, g in zip(sweep_h, gains) if g is not None],
                    [g for g in gains if g is not None],
                    color=colors[d],
                    lw=2,
                    marker="o",
                    ms=5,
                    mec=SURFACE,
                    mew=1,
                    label=f"ASR delay {d} ms",
                )
        ax.set_xticks(sweep_h)
        ax.set_xticklabels([str(h) for h in sweep_h], fontsize=8, rotation=60)
        ax.set_xlabel("Horizon h (ms)")
        ax.set_title(f"ERC ≈ {erc}", loc="left", color=INK, fontsize=11)
    axes[0].set_ylabel("Fusion − best single system (HEA points)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(
        f"Where audio adds to the text model, eval set {FIGURE_SET} (T-LM and audio model both trained per horizon)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{OUT_DIR}/fusion_gain_by_horizon.png", facecolor=SURFACE)
    print("wrote", f"{OUT_DIR}/fusion_gain_by_horizon.png")
    # C. absolute HEA by horizon at 0 ms, three ERC budgets
    fig, axes = new_figure(1, 3, figsize=(12, 4.0), dpi=200, sharey=True)
    L += [
        "",
        "## absolute HEA by horizon, ASR delay 0 ms, paper filter: audio / T-LM / fusion ('*' = ERC off target by > 2)",
    ]
    for ax, erc in zip(axes, FIGURE_HORIZON_ERCS):
        style_axes(ax)
        L.append(f"ERC ~ {erc}: " + " | ".join(str(h) for h in sweep_h))
        for name, label, color, mk in LINES:
            pts = [(h, hor(0, h, name)[erc]) for h in sweep_h]
            ok = [(h, r["HEA"]) for h, r in pts if abs(r["ERC"] - erc) <= 2]
            L.append(
                f"   {name:10s} "
                + " ".join(
                    f"{r['HEA']:5.1f}{'*' if abs(r['ERC'] - erc) > 2 else ' '}"
                    for _, r in pts
                )
            )
            ax.plot(
                [h for h, _ in ok],
                [v for _, v in ok],
                color=color,
                lw=2,
                marker=mk,
                ms=5,
                mec=SURFACE,
                mew=1,
                label=label,
            )
        ax.set_xticks(sweep_h)
        ax.set_xticklabels([str(h) for h in sweep_h], fontsize=8, rotation=60)
        ax.set_xlabel("Horizon h (ms)")
        ax.set_title(f"ERC ≈ {erc}", loc="left", color=INK, fontsize=11)
    percent_axis(axes[0], 0, 80)
    axes[0].set_ylabel("HEA at matched ERC")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle(
        f"HEA by horizon at 0 ms ASR delay, eval set {FIGURE_SET} (turns longer than h; T-LM and audio model both trained per horizon)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{OUT_DIR}/fusion_hea_by_horizon_d0.png", facecolor=SURFACE)
    print("wrote", f"{OUT_DIR}/fusion_hea_by_horizon_d0.png")
    # D. short horizons: HEA vs delay
    for H in FIGURE_SHORT_HORIZONS:
        if H not in HORIZONS:
            continue
        fig, axes = new_figure(1, 3, figsize=(12, 4.0), dpi=200, sharey=True)
        L += [
            "",
            f"## h = {H} ms: absolute HEA vs ASR delay, paper filter: audio / T-LM / fusion ('*' = ERC off target by > 2)",
        ]
        for ax, erc in zip(axes, FIGURE_DELAY_ERCS):
            style_axes(ax)
            L.append(f"ERC ~ {erc}: " + " | ".join(str(d) for d in DELAYS_MS))
            for name, label, color, mk in LINES:
                pts = [(d, hor(d, H, name)[erc]) for d in DELAYS_MS]
                ok = [(d, r["HEA"]) for d, r in pts if abs(r["ERC"] - erc) <= 2]
                L.append(
                    f"   {name:10s} "
                    + " ".join(
                        f"{r['HEA']:5.1f}{'*' if abs(r['ERC'] - erc) > 2 else ' '}"
                        for _, r in pts
                    )
                )
                ax.plot(
                    [d for d, _ in ok],
                    [v for _, v in ok],
                    color=color,
                    lw=2,
                    marker=mk,
                    ms=5,
                    mec=SURFACE,
                    mew=1,
                    label=label,
                )
            ax.set_xticks(DELAYS_MS)
            ax.set_xticklabels([str(d) for d in DELAYS_MS], fontsize=8.5)
            ax.set_xlim(-80, DELAYS_MS[-1] + 80)
            ax.set_xlabel("Constant ASR delay (ms)")
            ax.set_title(f"ERC ≈ {erc}", loc="left", color=INK, fontsize=11)
        percent_axis(axes[0], 20, 80)
        axes[0].set_ylabel("HEA at matched ERC")
        axes[0].legend(frameon=False, fontsize=9, loc="lower left")
        fig.suptitle(
            f"h = {H} ms: HEA vs ASR delay, eval set {FIGURE_SET} (turns longer than h; audio has no delay; T-LM and audio model both trained for h = {H})",
            x=0.01,
            ha="left",
            color=INK,
            fontsize=12,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(f"{OUT_DIR}/fusion_by_delay_h{H}.png", facecolor=SURFACE)
        print("wrote", f"{OUT_DIR}/fusion_by_delay_h{H}.png")
    open(f"{OUT_DIR}/fusion_summary_{FIGURE_SET}.txt", "w").write("\n".join(L) + "\n")
    print("wrote", f"{OUT_DIR}/fusion_summary_{FIGURE_SET}.txt")


if __name__ == "__main__":
    main()
