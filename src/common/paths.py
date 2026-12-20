"""Repository paths. Everything in this repo is addressed relative to the repository root, so every entry point calls
`chdir_root()` first and then uses plain relative paths (`data/...`, `output/...`, `results/...`).

    data/     datasets, checkpoints, VAD / resample intermediates   (git-ignored; built by src/setup/)
    output/   model outputs, probability dumps, logs                (git-ignored; built by the experiments)
    results/  every reported table, json and figure                 (tracked; written by src/experiments/)

If the data must live elsewhere, symlink `data/` (and/or `output/`) to that location; the authors' pipeline reads the
relative paths in configs/epa/*.yaml and does not take an environment override.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = "data"
OUTPUT = "output"
RESULTS = "results"


def chdir_root():
    """cd to the repository root and make `src.*` importable; call it at the top of every entry script."""
    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    return ROOT


def read_ids(path):
    """One dialogue id per line."""
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]
