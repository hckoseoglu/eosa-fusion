"""exp1 — Audio-only baseline: the authors' EPA model (h = 960 ms) on SpokenWOZ

WHAT      Runs the released EPA checkpoint over whole dialogues and scores it with the paper's metric sweep
          (MRA / PAR / ERC / HEA over 40 thresholds), on the pinned 50 dialogues and on the full test set.
HOW       The authors' pipeline (run.py): Silero VAD inside each ASR segment -> 24 kHz resample -> Mimi codec
          (12.5 Hz) -> two-stream causal transformer -> sigmoid per 80 ms frame
REQUIRES  data/SpokenWOZ_full/ and data/SpokenWOZ/ (src/setup/prepare_spokenwoz.py); a GPU for the full test set
          (~30 min on an A40; CPU/MPS: ~1 min per dialogue).
MODELS    audio: EPA_CHECKPOINT (Hugging Face repo, fetched by src/setup/setup_epa_checkpoint.py; sha256 4c1a51e3…),
          trained by the authors for h = 960 ms only, never fine-tuned here.  Mimi: kyutai/mimi (frozen, from HF).
OUTPUTS   output/audio_dump/<set>/<dialogue>.pt (+ <set>_slim/)        per-frame probabilities, aligned labels
          data/dump*/spokenwoz/processed_test.json                      VAD-refined turn bounds (reused by exp0/2/3/4)
          results/audio/epa_metrics_audio_<set>_h960.{txt,json}         the sweep tables
          results/audio/erc_vs_hea.png, par_vs_mra.png                   trade-off figures
RUN       python src/experiments/exp1_audio_epa.py --set DEVICE='"cuda"'
          python src/experiments/exp1_audio_epa.py --set LIMIT=2 --set SETS='["test50"]'     (smoke test, CPU)
          Cluster: sbatch src/hpc/exp1_audio_epa.sbatch
"""

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.common.experiment import run, settings, stage  # noqa: E402

PY = sys.executable

# ============================== SETTINGS (edit here) ==============================
STAGES = ["checkpoint", "infer", "slim", "table", "figures"]
EPA_CHECKPOINT = "viks66/endpoint-anticipation"
HORIZON_MS = 960  # the horizon the released checkpoint predicts (single-horizon model); names tables and run folders
  # Hugging Face repo of the authors' h = 960 ms model (best_val_acc.pt + config.yaml)
SETS = [
    "test50",
    "test",
]  # "test50" = the pinned 50 dialogues, "test" = the full 1,000-dialogue test set
DEVICE = "cpu"  # "cuda" on a GPU machine, "mps" on Apple silicon, "cpu" otherwise
LIMIT = None  # only the first N dialogues of each set (smoke test); None = all
ERC_TARGETS = (25, 20, 10)  # ERC budgets at which the tables are read
# where each set lives (data config, inference config, dump directory, table name)
SET_CFG = {
    "test50": dict(
        data="configs/epa/data_test50.yaml",
        infer="configs/epa/infer_test50.yaml",
        dump="output/audio_dump/test50",
        table=f"epa_metrics_audio_test50_h{HORIZON_MS}",
    ),
    "test": dict(
        data="configs/epa/data_test.yaml",
        infer="configs/epa/infer_test.yaml",
        dump="output/audio_dump/full",
        table=f"epa_metrics_audio_test1000_h{HORIZON_MS}",
    ),
}
OUT_DIR = "results/audio"
# ==================================================================================


def main():
    stages, _ = settings(globals(), __doc__)
    if LIMIT:  # smoke test: never touch the real dumps and results
        globals()["OUT_DIR"] = "output/smoke/results_audio"
        for cfg in SET_CFG.values():
            cfg["dump"] = cfg["dump"].replace("output/audio_dump/", "output/smoke/audio_dump/")
    os.makedirs(OUT_DIR, exist_ok=True)
    for s in SETS:
        cfg = SET_CFG[s]
        run_name = f"epa_h{HORIZON_MS}_{s}"
        if stage("checkpoint", stages, s):
            run(
                f"{PY} src/setup/setup_epa_checkpoint.py --name {run_name} --data_config {cfg['data']} --repo {EPA_CHECKPOINT}"
            )
        if stage("infer", stages, s):
            extra = f" --limit {LIMIT}" if LIMIT else ""
            run(
                f"{PY} run.py --config {cfg['infer']} --infer {run_name} --device {DEVICE} --dump_dir {cfg['dump']}{extra}",
                log=f"output/exp1_{s}.log",
            )
            print(f"dump files: {len(os.listdir(cfg['dump']))} in {cfg['dump']}")
        if stage("slim", stages, s):
            from src.common.dumps import slim_dump

            print(
                slim_dump(cfg["dump"], cfg["dump"] + "_slim"),
                "dialogues ->",
                cfg["dump"] + "_slim",
            )
        if stage("table", stages, s):
            from src.common.dumps import load_dump
            from src.common.metrics import matched_rows, sweep, write_table

            probs, aligned = load_dump(cfg["dump"] + "_slim")
            n, nt, rows = sweep(probs, aligned, HORIZON_MS)
            write_table(
                os.path.join(OUT_DIR, cfg["table"]),
                f"audio_epa_h{HORIZON_MS}",
                n,
                nt,
                rows,
                extra={"dump_dir": cfg["dump"] + "_slim"},
            )
            m = matched_rows(rows, ERC_TARGETS)
            print(
                f"{s}: {n} dialogues / {nt} turns | "
                + " | ".join(
                    f"ERC~{t}: HEA {m[t]['HEA']} PAR {m[t]['PAR']} MRA {m[t]['MRA_ms']:.0f}"
                    for t in ERC_TARGETS
                )
            )
    if stage("figures", stages):
        figures()


def figures():
    """ERC-vs-HEA and PAR-vs-MRA trade-off curves of the full test set and the pinned 50, from the tables."""
    import matplotlib.ticker as mt
    from src.common.metrics import read_table
    from src.common.plotting import BLUE, INK, MUTED, new_figure, save, style_axes

    sets = [
        ("full test set", SET_CFG["test"]["table"], BLUE, "-"),
        ("pinned 50 dialogues", SET_CFG["test50"]["table"], MUTED, (0, (4, 3))),
    ]
    for x, y, xl, yl, title, fname, fy in (
        (
            "ERC",
            "HEA",
            "ERC: expected redundant computation",
            "HEA: horizon entry accuracy",
            f"Audio EPA, h = {HORIZON_MS} ms: accuracy vs wasted speculative compute",
            "erc_vs_hea.png",
            "{:.0f}%",
        ),
        (
            "PAR",
            "MRA_ms",
            "PAR: premature anticipation rate",
            "MRA: median realized anticipation",
            f"Audio EPA, h = {HORIZON_MS} ms: how early vs how often too early",
            "par_vs_mra.png",
            "{:.0f} ms",
        ),
    ):
        fig, ax = new_figure(figsize=(6.4, 4.2), dpi=200)
        style_axes(ax, grid_axis="both", keep_left=True)
        for label, table, color, ls in sets:
            path = os.path.join(OUT_DIR, table + ".txt")
            if not os.path.exists(path):
                continue
            rows = read_table(path)
            ax.plot(
                [r[x] for r in rows],
                [r[y] for r in rows],
                color=color,
                lw=2,
                ls=ls,
                marker="o",
                ms=4,
                mec="#fcfcfb",
                mew=1,
                label=label,
            )
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: fy.format(v)))
        ax.legend(frameon=False, fontsize=10)
        ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
        print("wrote", save(fig, os.path.join(OUT_DIR, fname)))


if __name__ == "__main__":
    main()
