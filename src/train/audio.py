"""train/audio — Horizon-matched audio EPA models: the paper's multi-horizon model trained on SpokenWOZ

WHAT      Trains the authors' audio EPA model (6-layer two-stream causal transformer over frozen Mimi codes, the paper's
          recipe and config) on the SpokenWOZ train split with one output head per horizon of our experiments, so the
          audio side of exp4 / exp5 is horizon-matched like the T-LM side (today: the released h = 960 checkpoint at
          every horizon).  Two runs: "fcall" = 10 heads (every horizon), "fc960" = one head at 960 ms, the control
          against the released checkpoint (trained on SpokenWOZ + Switchboard; we have SpokenWOZ only).
HOW       codes: the frozen Mimi encoder over every train/dev/test dialogue ONCE, cached as the 8 integer code streams
          (src/data/mimi_codes.py; the authors' loader re-encodes every 40 s window every epoch, and does so without the
          dialogue's left context, which inference has) -> splits: processed_{train,val}.json for the pipeline from the
          train/dev meta of exp5 audio_traindev -> train: run.py with a derived copy of configs/epa/train_audio.yaml per
          run -> infer: the pipeline's dumps (one probability column per head) on the eval sets, slimmed per horizon
          into the one-column format exp4 / exp5 read -> tables: the sweep per horizon + a comparison with the released
          checkpoint on the same 984 dialogues.
REQUIRES  exp1 (test dumps / processed_test.json), exp5 audio_traindev (data/dump_traindev_meta/processed_test.json),
          the train/dev audio (src/setup/prepare_spokenwoz.py --train-audio), a GPU (codes ~3 h, a training run ~a night).
MODELS    configs/epa/train_audio.yaml = configs/forecasting/mimi/fcall_* (the paper) with our horizons / data / cache.
OUTPUTS   output/audio_codes/{train_dev,test}/<dialogue>.pt                       cached Mimi codes      (codes)
          data/dump_audio_train/spokenwoz/processed_{train,val}.json             pipeline inputs        (splits)
          output/audio_train/configs/*.yaml, output/audio_train/runs/<run name>/   derived configs, checkpoints (train)
          output/audio_train/dump_<run>_<set>[_h<H>_slim]/                         probability dumps      (infer)
          output/audio_train/dump_<run>_traindev[_h<H>_slim]/                      train/dev probabilities from the
                                                                                   cached codes, for exp5   (traindev)
          results/audio_matched/epa_metrics_audio_<run>_<set>_h<H>.{txt,json}, audio_matched_by_horizon.txt (tables)
          results/audio_matched/train_log_<run>.json, training_loss_curves.png   every training's per-epoch log and the
                                                                   training-vs-dev loss figure (loss_curves)
RUN       python src/train/audio.py --stages codes,splits          (GPU; cluster: sbatch src/hpc/train_audio_codes.sbatch)
          python src/train/audio.py --stages train --set 'RUN_NAMES=["fcall"]'   (cluster: RUN=fcall sbatch src/hpc/train_audio.sbatch)
          python src/train/audio.py --stages infer,tables                        (cluster: sbatch src/hpc/train_audio_infer.sbatch)
          SCRIPT=src/train/audio.py STAGES=loss_curves sbatch src/hpc/cpu_stage.sbatch   (cluster, CPU: logs + loss figure of every run)
          Smoke (laptop, CPU, 8 test dialogues, 1 epoch):  python src/train/audio.py --set SMOKE=True
"""

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.common.experiment import run, settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["codes", "splits", "train", "infer", "traindev", "tables", "loss_curves"]
HORIZONS_MS = [240, 320, 480, 640, 960, 1280, 1600, 1920, 2240, 2560]  # every horizon of the experiments
RUNS = {
    "fcall": HORIZONS_MS,  # the paper's multi-horizon model with our 10 heads: the one exp4 / exp5 use
    "fc960": [960],  # single head at the released checkpoint's horizon: the control for "SpokenWOZ-only" training
}  # run name -> horizons of its output heads (in this order; column i of the dump = head i)
RUN_NAMES = None  # subset of RUNS to train / infer / tabulate, e.g. ["fcall"]; None = all
EVAL_SETS = {
    "test1000": ("configs/epa/infer_test.yaml", "configs/epa/data_test.yaml"),
    "test50": ("configs/epa/infer_test50.yaml", "configs/epa/data_test50.yaml"),
}  # eval set -> (exp1 inference config, its data config); at inference the pipeline takes the data paths from the yaml
# stored next to the checkpoint, so each run gets a per-set checkpoint folder whose yaml points at that data config
TRAIN_IDS, DEV_IDS = "results/fusion/train_ids.txt", "results/fusion/dev_ids.txt"  # the T-LM's splits (4,200 / 500)
SPLIT_NAME = "full"  # name of the training set: "full" = TRAIN_IDS as above (every output keeps its old name); anything else (e.g.
# "bb3200", "fold_a" with TRAIN_IDS = results/splits/<set>.txt, the clean fusion round) gets its own dump folder, data yaml, run and
# output names "<run>_<SPLIT_NAME>" (dump_fcall_bb3200_test1000, latent_fcall_fold_a_traindev, ...), so several training sets coexist
INFER_LIMIT = None  # infer: only the first N test dialogues (run.py --limit): enough to create the per-set checkpoint folder that
# `traindev` needs when a model's own test dumps are not wanted (an out-of-fold model), e.g. on a laptop without the container
TRAINDEV_SET = "test1000"  # traindev: the eval set whose per-set checkpoint folder (written by `infer`) the model is loaded from
TRAINDEV_IDS = None  # traindev: restrict the train/dev pass (dumps + latents) to these dialogues (a file), e.g. the other fold's
# dialogues for an out-of-fold model or the heads' set for the full model; None = all 4,700
TRAINDEV_META = "data/dump_traindev_meta/processed_test.json"  # exp5 audio_traindev: the 4,700 train/dev dialogues processed
TEST_META = "data/dump_full/spokenwoz/processed_test.json"  # exp1
AUDIO_TRAINDEV = "data/SpokenWOZ_full/audio_5700_train_dev"  # stereo 8 kHz wavs (channel 0 = user, 1 = system)
AUDIO_TEST = "data/SpokenWOZ_full/audio_5700_test"
TRAIN_TEMPLATE = "configs/epa/train_audio.yaml"  # the paper's config with our changes; per-run copies are derived from it
DATA_TEMPLATE = "configs/epa/data_audio_train.yaml"
CODES_DIR = "output/audio_codes"  # <CODES_DIR>/{train_dev,test}/<dialogue>.pt
DUMP_DIR = "data/dump_audio_train"  # the pipeline's dump folder for the train / val modes (processed json, filtered json)
ROOT = "output/audio_train"  # derived configs, run folders (checkpoints), probability dumps
EPOCHS = None  # None = the template's 50 (early stopping, patience 6)
TRAIN_WORKERS = 8  # DataLoader workers of the train / val loaders (0 on macOS)
DEVICE = "auto"
ERC_TARGETS = (25, 20, 10)
OUT_DIR = "results/audio_matched"
SMOKE = False  # 8 test dialogues as train/val/test, 1 epoch, CPU-sized; everything under output/smoke/audio_train
LATENT = False  # traindev: also store the 1024-d pre-head state of every frame (float16, ~4 MB per dialogue, ~19 GB for
# train/dev) under <ROOT>/latent_<run>_traindev/ -- the audio input of the fusion rungs F1 / F2 (exp7).  The test set's
# latents are inside the full test dump (dump_<run>_test1000) already.  Only missing files are written
LATENT_BLOCK = None  # with LATENT: None = the pre-head state (after the last block, what the heads see); an int A = the outputs of
# block A of both stream transformers, concatenated (the depth sweep's "audio block A", exp7), written to latent_<run>_<split>_A<A>/
LATENT_SPLIT = "traindev"  # with LATENT and LATENT_BLOCK: "traindev" or "test1000" (the test set needs its own block-A export; its
# final states are in the full test dump); any other label (e.g. "dev") = train/dev dialogues (TRAINDEV_IDS) into their own folder
# latent_<run>_<label>_A<A> without dumps -- exp7 export_fold keeps a fold model's dev states apart from its out-of-fold half.
# (original comment continues:)
# final states are in the full test dump).  Without LATENT_BLOCK the stage always runs over train/dev (it also writes the dumps)
# ==================================================================================

PY = sys.executable


def runs():
    return {k: v for k, v in RUNS.items() if RUN_NAMES is None or k in RUN_NAMES}


def tag(name):
    """Output name of a run: <run> for the full training set, <run>_<SPLIT_NAME> otherwise."""
    return name if SPLIT_NAME == "full" else f"{name}_{SPLIT_NAME}"


def data_yaml_name():
    return "data_audio_train" + ("" if SPLIT_NAME == "full" else f"_{SPLIT_NAME}")


def run_name(name):
    """The pipeline names a run <data config basename>__<train config basename> (used for OUR per-set checkpoint folders)."""
    return f"{data_yaml_name()}__train_{tag(name)}"


def run_dir(P, name):
    """The run folder the pipeline actually wrote: found by its train-config half, because the pipeline mangles some data-config
    names (12 Nov 2026: data_audio_train_fold_a -> data_audio_train_fold_); falls back to the predicted name."""
    hits = sorted(glob.glob(f"{P['runs']}/*__train_{tag(name)}"))
    return hits[-1] if hits else f"{P['runs']}/{run_name(name)}"


def paths():
    root = "output/smoke/audio_train" if SMOKE else ROOT
    return {
        "root": root,
        "codes": "output/smoke/audio_codes" if SMOKE else CODES_DIR,
        "dump": f"{root}/dump_pipeline" if SMOKE else (DUMP_DIR if SPLIT_NAME == "full" else f"{DUMP_DIR}_{SPLIT_NAME}"),
        "configs": f"{root}/configs",
        "runs": f"{root}/runs",
        "out": "output/smoke/results_audio_matched" if SMOKE else OUT_DIR,
    }


def device():
    from src.tlm.model import pick_device

    return pick_device("cpu" if SMOKE and DEVICE == "auto" else DEVICE)


def main():
    stages, _ = settings(globals(), __doc__)
    P = paths()
    for d in P.values():
        os.makedirs(d, exist_ok=True)
    if stage("codes", stages):
        codes(P)
    if stage("splits", stages):
        splits(P)
    if stage("train", stages):
        for name in runs():
            train(P, name)
    if stage("infer", stages):
        for name in runs():
            infer(P, name)
    if stage("traindev", stages):
        for name in runs():
            traindev(P, name)
    if stage("tables", stages):
        tables(P)
    if stage("loss_curves", stages):
        loss_curves(P)


# ----------------------------------------------------------------------------- codes (GPU, once)
def codes(P):
    from src.data.mimi_codes import cache_codes

    dev = device()
    if SMOKE:   # no train/dev audio on a laptop: 8 test dialogues stand in for everything
        cache_codes(TEST_META, AUDIO_TEST, f"{P['codes']}/test", device=dev, limit=8)
        return
    cache_codes(TEST_META, AUDIO_TEST, f"{P['codes']}/test", device=dev)
    cache_codes(TRAINDEV_META, AUDIO_TRAINDEV, f"{P['codes']}/train_dev", device=dev)


# ----------------------------------------------------------------------------- splits (CPU, seconds)
def splits(P):
    """processed_{train,val}.json for the pipeline (+ empty preprocessed / vad stubs, so it skips its own preprocessing)."""
    from src.common.paths import read_ids

    d = f"{P['dump']}/spokenwoz"
    os.makedirs(d, exist_ok=True)
    if SMOKE:
        keys = sorted(json.load(open(TEST_META)))[:8]
        meta = json.load(open(TEST_META))
        split = {"train": keys[:6], "val": keys[6:8]}
    else:
        meta = json.load(open(TRAINDEV_META))
        split = {"train": [k for k in read_ids(TRAIN_IDS) if k in meta], "val": [k for k in read_ids(DEV_IDS) if k in meta]}
    for mode in ("train", "val", "test"):
        for stub in ("preprocessed", "vad_processed"):
            json.dump({}, open(f"{d}/{stub}_{mode}.json", "w"))
    for mode, keys in split.items():
        json.dump({k: meta[k] for k in keys}, open(f"{d}/processed_{mode}.json", "w"))
        print(f"{mode}: {len(keys)} dialogues -> {d}/processed_{mode}.json")
    # the files every run shares, written ONCE here so that runs training at the same time only read them: the data
    # yaml and the pipeline's length-filtered json (two runs writing it concurrently corrupted it on 4 Nov)
    import yaml
    from easydict import EasyDict

    from src.data.data_processing import handle_length_filtering

    data_cfg = write_data_yaml(P)
    label_params = yaml.safe_load(open(TRAIN_TEMPLATE))["data"]["label_params"]
    cfg = EasyDict({"data": {**data_cfg["data"], "label_params": label_params}})
    for mode, keys in split.items():
        n = len(handle_length_filtering(cfg, json.load(open(f"{d}/processed_{mode}.json")), mode, "spokenwoz"))
        print(f"{mode}: {n} dialogues pass the length filter (>= {label_params['context_in_sec'] + label_params['extra_offset']:g} s)")


def data_yaml_path(P):
    return f"{P['configs']}/{data_yaml_name()}.yaml"


def write_data_yaml(P):
    import yaml

    data_cfg = yaml.safe_load(open(DATA_TEMPLATE))
    data_cfg["data"]["save_paths"]["dump"] = P["dump"] + "/"
    data_cfg["data"]["num_train_workers"] = 0 if SMOKE else TRAIN_WORKERS
    yaml.safe_dump(data_cfg, open(data_yaml_path(P), "w"), sort_keys=False)
    return data_cfg


# ----------------------------------------------------------------------------- configs
def derived_configs(P, name):
    """The train yaml of a run, written from the repo template with this experiment's paths (the shared data yaml and
    the filtered json come from the `splits` stage, so concurrent runs never write the same file)."""
    import yaml

    data_path = data_yaml_path(P)
    assert os.path.exists(data_path), f"{data_path} missing: run the splits stage first"
    cfg = yaml.safe_load(open(TRAIN_TEMPLATE))
    cfg["data"]["label_params"]["forecast_intervals_ms"] = list(RUNS[name])
    cfg["data"]["audio_params"]["codes_dir"] = f"{P['codes']}/{'test' if SMOKE else 'train_dev'}"
    cfg["data_config"] = data_path
    cfg["run_params"]["save_folder"] = P["runs"]
    if EPOCHS or SMOKE:
        cfg["run_params"]["epochs"] = 1 if SMOKE else EPOCHS
    train_path = f"{P['configs']}/train_{tag(name)}.yaml"
    yaml.safe_dump(cfg, open(train_path, "w"), sort_keys=False)
    return train_path


# ----------------------------------------------------------------------------- train (GPU)
def train(P, name):
    train_path = derived_configs(P, name)
    print(f"=== train {name}: heads {RUNS[name]} -> {P['runs']}/{run_name(name)} (or the pipeline's own spelling of it)")
    run(f"{PY} run.py --config {train_path} --device {device()}", log=f"{P['root']}/train_{tag(name)}.log")
    log = f"{run_dir(P, name)}/train.json"
    if os.path.exists(log):
        hist = json.load(open(log))
        best = max(hist, key=lambda r: r.get("val_accuracy", 0))
        print(f"{name}: {len(hist)} epochs, best val accuracy {best.get('val_accuracy')} at epoch {best['epoch']}")


# ----------------------------------------------------------------------------- infer (GPU) -> per-horizon slim dumps
def infer(P, name):
    import yaml

    from src.common.dumps import slim_dump

    for set_name, (template, data_config) in EVAL_SETS.items():
        if SMOKE and set_name != "test50":   # the pinned-50 view is the set exp1's laptop smoke prepared (data/dump/)
            continue
        # the checkpoint folder of this run FOR THIS EVAL SET: the weights + the training yaml with data_config pointing
        # at the set's data config (the pipeline reads the data paths from the yaml beside the checkpoint, like exp1's
        # data/ckpt/<run>/train_config.yaml); the codes_dir is dropped: inference runs on audio
        ck_root = f"{P['root']}/infer_runs/{set_name}"
        ck = f"{ck_root}/{run_name(name)}"
        os.makedirs(ck, exist_ok=True)
        src_ckpt = os.path.abspath(f"{run_dir(P, name)}/best_val_acc.pt")
        dst_ckpt = f"{ck}/best_val_acc.pt"
        if os.path.lexists(dst_ckpt):
            os.remove(dst_ckpt)
        os.symlink(src_ckpt, dst_ckpt)
        tcfg = yaml.safe_load(open(f"{run_dir(P, name)}/train_{tag(name)}.yaml"))
        tcfg["data_config"] = data_config
        tcfg["data"]["audio_params"].pop("codes_dir", None)
        for f in os.listdir(ck):
            if f.endswith(".yaml"):
                os.remove(f"{ck}/{f}")
        yaml.safe_dump(tcfg, open(f"{ck}/train_config.yaml", "w"), sort_keys=False)
        cfg = yaml.safe_load(open(template))
        cfg["infer_params"]["checkpoint_folder"] = ck_root
        cfg["infer_params"]["dump_dir"] = f"{P['root']}/dump_{tag(name)}_{set_name}"
        cfg["wandb"]["run_name"] = run_name(name)
        path = f"{P['configs']}/infer_{tag(name)}_{set_name}.yaml"
        yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
        run(
            f"{PY} run.py --config {path} --infer {run_name(name)} --device {device()}{' --limit 2' if SMOKE else (f' --limit {INFER_LIMIT}' if INFER_LIMIT else '')}",
            log=f"{P['root']}/infer_{tag(name)}_{set_name}.log",
        )
        for i, h in enumerate(RUNS[name]):
            n = slim_dump(cfg["infer_params"]["dump_dir"], f"{P['root']}/dump_{tag(name)}_{set_name}_h{h}_slim", head=i)
            print(f"{tag(name)} {set_name} h = {h}: {n} dialogues -> dump_{tag(name)}_{set_name}_h{h}_slim")


# ----------------------------------------------------------------------------- traindev (GPU, minutes) -> fusion input
def traindev(P, name):
    """The trained run over the train/dev dialogues FROM THE CACHED CODES (no audio): the probabilities the fusion head
    (exp5) is fitted on, in the pipeline's dump format (one column per head), slimmed per horizon like the test dumps.
    The model's `infer` decodes the codes with the frozen quantizer, exactly what the encoder path computes.
    Runs on CUDA (4,700 dialogues in ~20 min) or CPU; the authors' model does not run on MPS."""
    import torch

    from src.common.dumps import slim_dump
    from src.data.mimi_codes import load_codes_window
    from src.tlm.evaluate import aligned_for
    from src.utils.common import load_config, load_run
    from src.utils.run_utils import load_checkpoint

    set_name = "test50" if SMOKE else TRAINDEV_SET   # the per-set checkpoint folder written by `infer` (any set: same weights)
    infer_yaml = f"{P['configs']}/infer_{tag(name)}_{set_name}.yaml"
    assert os.path.exists(infer_yaml), f"{infer_yaml} missing: run the infer stage first"
    cfg = load_config([infer_yaml])
    cfg.infer_params.device = device()
    model, cfg, _, _ = load_run(cfg)
    model = load_checkpoint(path=f"{P['root']}/infer_runs/{set_name}/{run_name(name)}/best_val_acc.pt", model=model)
    model = model.to(cfg.run_params.device).eval()   # the trainer does this move; here we drive the model ourselves
    n_heads = len(cfg.data.label_params.forecast_intervals_ms)
    assert list(cfg.data.label_params.forecast_intervals_ms) == list(RUNS[name]), (cfg.data.label_params.forecast_intervals_ms, RUNS[name])
    split = LATENT_SPLIT if (LATENT and LATENT_BLOCK) else "traindev"
    test_split = SMOKE or split == "test1000"
    meta = json.load(open(TEST_META if test_split else TRAINDEV_META))
    keys = sorted(meta)[:2] if SMOKE else sorted(meta)
    if TRAINDEV_IDS and not SMOKE:
        from src.common.paths import read_ids
        wanted = set(read_ids(TRAINDEV_IDS)); keys = [k for k in keys if k in wanted]
    codes_dir = f"{P['codes']}/{'test' if test_split else 'train_dev'}"
    out = f"{P['root']}/dump_{tag(name)}_traindev"
    write_dump = split == "traindev"           # the test set's dumps come from the pipeline (infer stage)
    os.makedirs(out, exist_ok=True)
    lat_dir = (f"{P['root']}/latent_{tag(name)}_{split}" + (f"_A{LATENT_BLOCK}" if LATENT_BLOCK else "")) if LATENT else None
    if lat_dir:
        os.makedirs(lat_dir, exist_ok=True)
    taps = {}
    if LATENT_BLOCK:   # the output of block A of each stream transformer (moshi StreamingTransformer.layers), captured per forward
        for m in ("model1", "model2"):
            getattr(model, m).layers[LATENT_BLOCK - 1].register_forward_hook(lambda mod, inp, o, m=m: taps.__setitem__(m, o))
    done = 0
    with torch.no_grad():
        for k in keys:
            need_dump = write_dump and not os.path.exists(f"{out}/{k}.pt")
            need_lat = lat_dir is not None and not os.path.exists(f"{lat_dir}/{k}.pt")
            if not (need_dump or need_lat):
                continue
            al, start, T = aligned_for(meta[k]["ch0"]["segments"])
            assert abs(start) < 1e-6, f"{k}: dialogue grid does not start at 0 ({start})"
            codes = load_codes_window(codes_dir, k, 0.0, T)[None]                      # [1, 2, nq, T]
            probs = model.infer(codes, torch.zeros(1, T, n_heads), init_hidden=True)  # [1, T, n_heads], sigmoid
            if need_dump:
                torch.save({"key": k, "probs": probs[0].float().cpu(), "aligned_labels": torch.as_tensor(al),
                            "start_time": 0.0, "end_time": float(T / 12.5), "freq": 12.5}, f"{out}/{k}.pt")
            if need_lat:   # the pipeline's full dumps store the final tensor under "latent"; block A: user | system outputs of that block
                lat = torch.cat([taps["model1"], taps["model2"]], dim=-1)[0] if LATENT_BLOCK else model._last_latent[0]
                torch.save({"key": k, "latent": lat.to(torch.float16).cpu(), **({"block": LATENT_BLOCK} if LATENT_BLOCK else {})}, f"{lat_dir}/{k}.pt")
            done += 1
            if done % 500 == 0:
                print(f"{name} traindev: {done} dialogues", flush=True)
    print(f"{name} traindev: {done} new, {len(keys)} dialogues -> {out}" + (f" (+ latents -> {lat_dir})" if lat_dir else ""))
    if not write_dump:
        return
    for i, h in enumerate(RUNS[name]):
        n = slim_dump(out, f"{P['root']}/dump_{tag(name)}_traindev_h{h}_slim", head=i)
        print(f"{tag(name)} traindev h = {h}: {n} dialogues -> dump_{tag(name)}_traindev_h{h}_slim")



def loss_curves(P):
    """Stage loss_curves: copies every trained run's per-epoch log (<runs>/<data>__train_<tag>/train.json: the pipeline's train_total /
    val_total / val_accuracy per epoch) to <OUT_DIR>/train_log_<tag>.json (cluster side; a laptop has nothing to copy) and draws
    <OUT_DIR>/training_loss_curves.png from the copies: one panel per run (fcall, fc960, fcall_bb3200, fcall_fold_a, ...), training loss
    solid vs dev loss dashed against the epoch, an open dot at the selected checkpoint (best dev accuracy, the pipeline's criterion).
    The human check of every audio training (18 Nov 2026): dashed rising while solid falls = over-fitting, both still falling = under-training."""
    import shutil

    from src.common.plotting import new_figure, save, style_axes

    n_copy = 0
    for d in sorted(glob.glob(f"{P['runs']}/*__train_*")):
        if os.path.exists(f"{d}/train.json"):
            shutil.copy(f"{d}/train.json", f"{P['out']}/train_log_{os.path.basename(d).split('__train_', 1)[1]}.json")
            n_copy += 1
    logs = sorted(glob.glob(f"{P['out']}/train_log_*.json"))
    if not logs:
        print(f"loss_curves: no training logs under {P['out']}")
        return
    fig, axes = new_figure(1, len(logs), figsize=(3.2 * len(logs), 3.6), squeeze=False)
    for ax, p in zip(axes[0], logs):
        hist = json.load(open(p))
        name = os.path.basename(p)[len("train_log_"):-len(".json")]
        ep = [r["epoch"] + 1 for r in hist]
        tr = [r.get("train_total") for r in hist]
        dv = [r.get("val_total") for r in hist]
        ax.plot(ep, tr, lw=1.0, marker=".", ms=3, label="training loss")
        ax.plot(ep, dv, lw=1.1, ls="--", marker=".", ms=3, label="dev loss")
        if any("val_accuracy" in r for r in hist):
            b = max(hist, key=lambda r: r.get("val_accuracy", 0))
            ax.plot(b["epoch"] + 1, b.get("val_total"), "o", ms=5, mfc="white", color=ax.lines[-1].get_color())
        ax.set_title(f"{name} ({len(hist)} epochs)", fontsize=9)
        ax.set_xlabel("epoch")
        style_axes(ax)
    axes[0][0].set_ylabel("loss")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.suptitle("Audio EPA trainings: training vs dev loss per epoch; open dot = selected checkpoint (best dev accuracy)", fontsize=9)
    save(fig, f"{P['out']}/training_loss_curves.png")
    print(f"loss_curves: {n_copy} logs copied, {len(logs)} trainings -> {P['out']}/training_loss_curves.png")

# ----------------------------------------------------------------------------- tables (CPU)
def tables(P):
    from src.common.dumps import load_dump
    from src.common.metrics import matched_rows, read_table, sweep, write_table

    out = P["out"]
    cells = {}
    for name, horizons in runs().items():
        for set_name in EVAL_SETS:
            for h in horizons:
                d = f"{P['root']}/dump_{tag(name)}_{set_name}_h{h}_slim"
                if not os.path.isdir(d):
                    continue
                probs, al = load_dump(d)
                n, nt, rows = sweep(probs, al, h)
                write_table(f"{out}/epa_metrics_audio_{tag(name)}_{set_name}_h{h}", f"audio_{tag(name)}_{set_name}_h{h}", n, nt, rows)
                cells[(name, set_name, h)] = (n, nt, matched_rows(rows, ERC_TARGETS))
    if not cells:
        print("tables: no dumps yet")
        return
    released = {}   # the released h = 960 checkpoint scored at every horizon (exp4, same 984 dialogues)
    for h in HORIZONS_MS:
        p = f"results/horizons/epa_metrics_audio_h{h}_test984.txt"
        if os.path.exists(p):
            released[h] = matched_rows(read_table(p), ERC_TARGETS)
    L = [
        "# Audio EPA models trained here (train/audio, SpokenWOZ train split, the paper's recipe, cached Mimi codes) vs the released",
        "# h = 960 checkpoint (SpokenWOZ + Switchboard) scored at every horizon (exp4).  Full test set, turns >= 1 s.  Cell = HEA at the",
        "# matched-ERC row, '*' = |ERC - target| > 2.  fcall = one model, one head per horizon; fc960 = single-head control.",
        "# src/train/audio.py --stages tables",
    ]
    names = list(runs())
    for t in ERC_TARGETS:
        L += ["", f"## HEA, ERC ~ {t}", f"{'h (ms)':>8} | {'released h960 ckpt':>18} | " + " | ".join(f"{n:>12}" for n in names)]
        for h in HORIZONS_MS:
            cs = [f"{released[h][t]['HEA']:5.1f}{'*' if abs(released[h][t]['ERC'] - t) > 2 else ' '}".rjust(18) if h in released else "n/a".rjust(18)]
            for n in names:
                c = cells.get((n, "test1000", h))
                cs.append((f"{c[2][t]['HEA']:5.1f}{'*' if abs(c[2][t]['ERC'] - t) > 2 else ' '}" if c else "n/a").rjust(12))
            L.append(f"{h:8d} | " + " | ".join(cs))
    n_dlg = next(iter(cells.values()))[0]
    L += ["", f"# {n_dlg} dialogues / {next(iter(cells.values()))[1]} turns per cell (eval set test1000)."]
    open(f"{out}/audio_matched_by_horizon.txt", "w").write("\n".join(L) + "\n")
    print("wrote", f"{out}/audio_matched_by_horizon.txt")


if __name__ == "__main__":
    main()
