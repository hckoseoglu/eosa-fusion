"""The small amount of plumbing every entry script in src/experiments/ and src/train/ shares.

Every experiment script has a SETTINGS block at the top: module-level UPPERCASE names with comments.  `settings()`
turns them into the run configuration and adds two command-line conveniences that do not change the defaults:

    --stages a,b      run only these stages (default: the script's STAGES list, in order)
    --set NAME=VALUE  override one SETTINGS name for this run; VALUE is a Python literal, e.g.
                      --set DELAYS_MS=[240] --set DEVICE='"cuda"' --set LIMIT=2
    --list            print the effective settings and exit

`run()` runs a shell command from the repository root, echoing it first, and stops the script if it fails.
"""
import argparse
import ast
import subprocess
import sys

from src.common.paths import chdir_root


def settings(g, description, presets=None):
    """g = the experiment module's globals().  Applies --set overrides in place and returns (stages, args).
    presets = {NAME: {value: {SETTING: override, ...}}}: when g[NAME] == value after the --set overrides, the preset's
    overrides are applied too (a round or smoke configuration), BEFORE --list prints, so --list shows the effective settings."""
    chdir_root()
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=None, help="comma-separated subset of STAGES to run")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a SETTINGS name (Python literal)")
    ap.add_argument("--list", action="store_true", help="print the effective settings and exit")
    args = ap.parse_args()
    names = [k for k, v in g.items() if k.isupper() and not k.startswith("_") and not callable(v)]
    overrides = []
    for item in args.set:
        name, _, value = item.partition("=")
        if name not in names:
            sys.exit(f"--set: unknown setting {name!r}; known: {', '.join(names)}")
        overrides.append((name, ast.literal_eval(value)))
    g.update(overrides)                       # first pass: picks the preset (e.g. ROUND='r2')
    for name, table in (presets or {}).items():
        if g.get(name) in table:
            g.update(table[g[name]])
    g.update(overrides)                       # an explicit --set always wins over the preset it selected (12 Nov 2026: the ROUND2
    # preset silently replaced the one-cell CELLS / CONTROL_CELLS lists the sbatch wrappers pass, so every array task ran every
    # cell and two tasks wrote the same run folder at once)
    stages = args.stages.split(",") if args.stages else list(g["STAGES"])
    unknown = [s for s in stages if s not in g["STAGES"]]
    if unknown:
        sys.exit(f"--stages: unknown {unknown}; available: {g['STAGES']}")
    if args.list:
        for k in names:
            print(f"{k} = {g[k]!r}")
        sys.exit(0)
    print("settings:", ", ".join(f"{k}={g[k]!r}" for k in names if k != "STAGES"))
    print("stages:", stages)
    return stages, args


def last_run(events, start="model"):
    """The events of the LAST training in an appended jsonl log: a run that was restarted into the same folder appends a second
    `model` event and restarts its step count, which would draw a line back to step 0 (the original T-LM grid, 28 Oct 2026)."""
    idx = [i for i, e in enumerate(events) if e.get("event") == start]
    return events[idx[-1]:] if idx else events


def run(cmd, log=None):
    """Run a shell command from the repository root (echoed).  With `log`, stdout+stderr go to that file."""
    print("$", cmd, (f"  > {log}" if log else ""), flush=True)
    if log:
        with open(log, "w") as f:
            r = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        if log:
            print(open(log).read()[-4000:])
        sys.exit(f"command failed ({r.returncode}): {cmd}")


def stage(name, stages, label=""):
    """True if `name` is among the requested stages; prints a banner either way (label = e.g. the set or delay)."""
    on = name in stages
    print(f"\n=== stage {name}{f' [{label}]' if label else ''}: {'run' if on else 'skip'}", flush=True)
    return on
