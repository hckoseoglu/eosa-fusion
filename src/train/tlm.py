"""train/tlm — the timing-aware text model (T-LM): one model per (EPA horizon, constant ASR delay) cell

WHAT      GPT-2 over the streaming transcript of the current user turn (+ 6 turns of context) with a <tick> token
          for every 80 ms frame that brings no new word and a learned "staleness" embedding, predicting "turn ends
          within h".  One model per (EPA horizon h, constant ASR delay d) cell, all trained on the full SpokenWOZ
          train split with the same recipe (only the label window changes with h); two ablations per ablation
          horizon (ticks only; ticks + context) that decompose where the score comes from.  The tables and figures
          built from these models are exp2 (src/experiments/exp2_tlm.py).
          Plus the STREAM-TRAINED model (stage train_stream, STREAM_TRAIN): the same recipe on a real streaming recogniser's
          words of the train split, every word at the frame it arrived in (exp8 writes the stream and scores the model).
          Seed REPLICATES (SEED = s > 0): any of these trainings again with another seed, in its own roots output/tlm_s<s> and
          results/tlm_s<s>, so that no seed-0 model is touched (exp8 scores them: its SEEDS).
HOW       vad: acoustic turn bounds of the train/dev turns (Silero VAD over the user channel, like the audio
          pipeline) -> train: fine-tune GPT-2 for one (h, d) cell -> ablations -> train_mixed -> train_stream: one model
          per horizon of STREAM_HORIZONS_MS on the recogniser's stream -> evaluate: one probability per
          frame on the test sets, scored with the same sweep as the audio model, at the cell's horizon (re-swept
          from the stored probabilities when they exist, REUSE_PROBS) -> traindev: the same model over the train/dev
          dialogues (the fusion head's training data, exp5) -> pack: store the checkpoint in half precision.
REQUIRES  data/SpokenWOZ_full/ with the train/dev audio (src/setup/prepare_spokenwoz.py --train-audio) for "vad";
          data/dump_full/spokenwoz/processed_test.json and data/dump/spokenwoz/processed_test.json (exp1) for
          "evaluate"; data/dump_traindev_meta/processed_test.json (exp5 stage audio_traindev) for "traindev";
          the recogniser's stream of the train/dev split for "train_stream" (exp8 stages transcribe,align,streams with
          EVAL_SETS=['traindev'] and the recogniser variant of the model's name).
          A GPU for training (~20 min per cell on an A40, 70 cells + 10 ablations); evaluate + traindev ~15 min per
          model on a GPU (a re-sweep from stored probabilities: ~2 min on a CPU).
MODELS    BACKBONE (Hugging Face "gpt2", 124M) fine-tuned here; checkpoints in output/tlm/h<H>/<model>/best
          (stored in CKPT_DTYPE after evaluation).
OUTPUTS   data/vad/train_dev_user_turns.json                       VAD turn bounds of the training set
          output/tlm/h<H>/d<D>/{best, test1000, test50, traindev, merged_frame_probs.pt}   one cell (h, d)
          output/tlm/h<H>/d0_<ablation>/{best, test1000, test50}   ablations (ABLATION_HORIZONS_MS, d = 0)
          output/tlm/h<H>/dmix/{best, test1000_d<D>, test50_d<D>, traindev_d<D>, merged_frame_probs_d<D>.pt}   the
                                                                    mixed-delay model scored at each delay (MIXED_DELAYS_MS)
          output/tlm/h<H>/<stream model>/best                      the stream-trained model (STREAM_TRAIN; tables: exp8)
          output/tlm_s<S>/h<H>/<model>/best, results/tlm_s<S>/...  the same models trained with seed S (SEED; scored by exp8)
          results/tlm/h<H>/epa_metrics_tlm_<model>_<set>_h<H>.{txt,json}  sweep tables; summary_*.json, best_val_*.json
          results/tlm/h<H>/train_log_<model>.jsonl, results/tlm/training_loss_curves[_other|_stream].png   every training's loss
                                                                   log and the training-vs-dev loss figures (loss_curves; also LOSS_CURVE_ROOTS)
RUN       SCRIPT=src/train/tlm.py STAGES=loss_curves sbatch src/hpc/cpu_stage.sbatch   (cluster, CPU: logs + loss figure of every training)
          python src/train/tlm.py --stages train,evaluate,traindev,pack \
                 --set "HORIZONS_MS=[960]" --set "DELAYS_MS=[240]" --set DEVICE='"cuda"'        # one cell
          python src/train/tlm.py --stages evaluate                                       # re-sweep every stored model
          Smoke: python src/train/tlm.py --stages train,evaluate,traindev,pack --set "HORIZONS_MS=[960]" \
                   --set "DELAYS_MS=[0]" --set SMOKE=True --set DEVICE='"cpu"'
          Cluster: sbatch --array=0-69%4 src/hpc/train_tlm_cells.sbatch     (one task per cell)
                   HORIZON_MS=240 NAME=ticksonly sbatch src/hpc/train_tlm_ablation.sbatch
                   sbatch src/hpc/train_tlm_stream.sbatch                (train_stream,pack,loss_curves: the stream-trained models;
                       one of them: EXTRA_SET="--set STREAM_NAMES=['timing_guard25']")
          Seed replicates of exp8's models (16 Dec 2026; for S in 1 2: every stream-trained model and the cells d0 / d240 / d480 at
          the four short horizons, one array task per model; then the loss figures of every root):
                   EXTRA_SET="--set SEED=$S" sbatch --array=0-23%1 src/hpc/train_tlm_stream.sbatch
                   STAGES=train,pack EXTRA_SET="--set SEED=$S --set HORIZONS_MS=[240,320,480,640] --set DELAYS_MS=[0,240,480]" \
                       sbatch --array=0-11%1 src/hpc/train_tlm_cells.sbatch
                   SCRIPT=src/train/tlm.py STAGES=loss_curves sbatch src/hpc/cpu_stage.sbatch
          Smoke of train_stream (after the exp8 smoke of the train/dev set, see exp8's RUN):
                 python src/train/tlm.py --stages train_stream,pack --set SMOKE=True --set "STREAM_HORIZONS_MS=[480]" \
                   --set "EVAL_MODELS=['h480/asr_guard25', 'h480/timing_guard25']" --set DEVICE='"cpu"'
"""

import glob
import json
import os
import re
import shutil
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.common.experiment import last_run, run, settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["vad", "train", "ablations", "train_mixed", "train_stream", "evaluate", "traindev", "pack", "loss_curves"]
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
ABLATION_HORIZONS_MS = [240, 480, 960, 1600, 2560]  # horizons at which the two ablations are trained (d = 0): the report
# horizon plus two shorter and two longer ones for the "where does the score come from, by horizon" table (4 Nov 2026)
BACKBONE = "gpt2"  # Hugging Face causal LM to fine-tune (GPT-2 small, 124M)
CONTEXT_TURNS = 6  # previous turns given as context (words only, role tokens)
TRAIN = dict(
    epochs=3,
    bs=32,
    lr=3e-5,
    head_lr=1e-3,
    max_len=1024,
    min_turn_s=2.0,
    eval_every=500,
    patience=4,
    num_workers=4,
)
SEED = 0  # the training seed of this run (initialisation of the new parameters, order of the training examples, dropout).  0 = the
# models of every table up to 16 Dec 2026.  s > 0 = a seed REPLICATE: the same stages, recipe and data with seed s, written to its
# own roots MODEL_DIR + "_s<s>" / OUT_DIR + "_s<s>" (output/tlm_s1, results/tlm_s1), so no seed-0 model or table is touched.
# Hikmet, 16 Dec 2026: three seeds for the stream-trained models of exp8 and the cells they are compared with (exp8 SEEDS)
ABLATIONS = {
    "ticksonly": "--no_words --context_turns 0",  # A: elapsed time only (learned turn-length prior)
    "ctxticks": "--no_words --context_turns 6",
}  # B: + dialogue context, no current-turn words
MIXED_DELAYS_MS = [0, 240, 480, 720, 960, 1440, 1920]  # the mixed-delay model "dmix" (stage train_mixed, one per horizon):
# every training turn gets one constant delay drawn uniformly from this list, so the model never knows the latency;
# evaluated at every constant delay of DELAYS_MS (tables tlm_dmix_at<D>).  [] = no mixed model
STREAM_TRAIN = {
    "asr_guard25": ("output/asr/kyutai_stt1b_guard25/traindev/stream_asr.json", "own"),
    "timing_guard25": ("output/asr/kyutai_stt1b_guard25/traindev/stream_timing.json", "delay"),
    "asr_nemo_fc480": ("output/asr/nemo_fc480/traindev/stream_asr.json", "own"),
    "timing_nemo_fc480": ("output/asr/nemo_fc480/traindev/stream_timing.json", "delay"),
    "asr_nemo_fc80": ("output/asr/nemo_fc80/traindev/stream_asr.json", "own"),
    "timing_nemo_fc80": ("output/asr/nemo_fc80/traindev/stream_timing.json", "delay"),
}  # the stream-trained models (stage train_stream), name -> (the measured word stream of the train/dev split the model reads
# instead of the dataset words at a constant delay, the staleness clock of a stream word).  Same recipe, same train / dev
# dialogues, same turns and labels as the cells; a model is named after its stream and has no delay.  exp8 scores it on the same
# stream of the test set (its STREAM_MODELS).  The streams are exp8's (stage streams), here of Kyutai's recogniser with the loop
# guard at 25 pieces (Hikmet's choice of 13 Dec 2026):
#   asr_guard25     the recogniser's own words, each at the frame it arrived in; clock "own" = the staleness counts from the
#                   recogniser's word start, the one time a live system has for a word ("version 2")
#   timing_guard25  the DATASET words, each at the arrival of its recognised counterpart; clock "delay" = the staleness counts from
#                   (arrival - the placeholder delay 0), the arrival itself: the model knows WHEN a word came and nothing of the
#                   dataset's own word times.  The control of 14 Dec 2026: asr_guard25 beats d480 on the dataset transcript; if
#                   this model does too, the reason is the real word timing, if not, the recogniser's words
#   asr_nemo_fc480 / timing_nemo_fc480   the same two models on the SECOND recogniser's streams (exp8 ENGINE = nemo_fc480: NVIDIA's
#                   streaming FastConformer transducer, look-ahead 480 ms; Hikmet, 14 Dec 2026): does the gain belong to Kyutai's model?
#   asr_nemo_fc80 / timing_nemo_fc80     the same two on that recogniser at a look-ahead of 80 ms (ENGINE = nemo_fc80; Hikmet, 15 Dec
#                   2026): its words come about 300 ms earlier.  Does a real low-delay stream train a clearly better text model?
STREAM_NAMES = None  # the keys of STREAM_TRAIN this run handles: train_stream trains them (a model that exists is trained again),
# pack / loss_curves leave the others alone (None = all; [] = none, e.g. a job of one cell while stream models are in training)
STREAM_HORIZONS_MS = [240, 320, 480, 640]  # the horizons a stream-trained model is trained at (the horizons of the fusion study, exp8)
EVAL_SETS = {
    "test1000": None,
    "test50": "results/selected_50_dialogues.txt",
}  # name -> id list (None = all 1,000)
TRAIN_DIALOGUE_IDS = None  # train: restrict the training AND validation dialogues to this id file (the clean fusion round:
# results/splits/backbone_train_plus_dev.txt = 3,200 backbone-train + the 500 dev); None = the whole train/dev split
TRAINDEV_IDS = None  # traindev: run the model over these train/dev dialogues only (a file; e.g. the heads' set); None = all 4,700
SELECT = "auc"  # train: checkpoint selection / early stopping on the dev split by frame "auc" (the T-LM grid) or "hea" (mean HEA at
# matched ERC 25 / 15 / 10 through the metric sweep, the reported metric; the fusion round's F3 models)
EVAL_MODELS = None  # models to evaluate / run over train-dev / pack, as "h<H>/<name>" (e.g. "h960/d0", "h960/d0_ticksonly");
# None = every cell of HORIZONS_MS x DELAYS_MS plus every ablation of ABLATION_HORIZONS_MS, the mixed-delay and the stream-trained models
REUSE_PROBS = True  # evaluate: re-sweep a model's stored <set>/frame_probs.pt when it exists (CPU, no model; e.g. after a change
# of the threshold grid in src/common/metrics.py) instead of running the model again; False = always run the model
CKPT_DTYPE = "float16"  # "pack" stores best/model.pt in this dtype (half the size: 80 checkpoints must fit the cluster
# quota); evaluate / traindev run before it, on the float32 weights.  None = keep float32
DEVICE = "auto"  # "cuda" / "mps" / "cpu" / "auto"
SMOKE = False  # True: 64 training turns, 1 epoch, 3 test / 3 train-dev dialogues (checks the pipeline, not a result)
VAD_WORKERS = 8

# data (layout of src/setup/prepare_spokenwoz.py), the VAD-refined test bounds written by exp1 and the train/dev
# bounds written by exp5 (stage audio_traindev)
TRAIN_JSON = "data/SpokenWOZ_full/text_5700_train_dev/data.json"
VAL_LIST = "data/SpokenWOZ_full/text_5700_train_dev/valListFile.json"
TRAIN_AUDIO = "data/SpokenWOZ_full/audio_5700_train_dev"
TEST_JSON = "data/SpokenWOZ_full/text_5700_test/data.json"
PROCESSED_TEST = "data/dump_full/spokenwoz/processed_test.json"
PROCESSED_TRAINDEV = "data/dump_traindev_meta/processed_test.json"
TRAIN_IDS = "results/fusion/train_ids.txt"  # only for the smoke run of "traindev" (3 of these dialogues)
VAD_JSON = "data/vad/train_dev_user_turns.json"
MODEL_DIR = "output/tlm"
LOSS_CURVE_ROOTS = [("output/tlm_r2", "results/tlm_r2"), ("output/tlm_r2_n800", "results/tlm_r2_n800"), ("output/tlm_r2_n1600", "results/tlm_r2_n1600"),
                    ("output/tlm_s1", "results/tlm_s1"), ("output/tlm_s2", "results/tlm_s2")]
# loss_curves: (MODEL_DIR, OUT_DIR) pairs of the OTHER training roots this script wrote (the clean fusion round's backbones and its
# learning-curve sets, exp7 BACKBONE_TLM_DIRS; the seed replicates of SEED = 1, 2), drawn after the default root; [] = the default root only
OUT_DIR = "results/tlm"  # the per-model sweep tables (results/tlm/h<H>/); exp2 builds the report tables from them
# ==================================================================================

PY = sys.executable


def models():
    """[(horizon, name)] of the models this run handles; name = d<D> (a cell), d0_<ablation>, dmix (mixed delay) or a key of
    STREAM_TRAIN (trained on a recogniser's stream; STREAM_NAMES picks among them)."""
    if EVAL_MODELS is not None:
        out = []
        for m in EVAL_MODELS:
            h, name = m.split("/")
            out.append((int(h[1:]), name))
        return out
    return (
        [(h, f"d{d}") for h in HORIZONS_MS for d in DELAYS_MS]
        + [(h, f"d0_{n}") for h in ABLATION_HORIZONS_MS for n in ABLATIONS]
        + ([(h, "dmix") for h in HORIZONS_MS] if MIXED_DELAYS_MS else [])
        + [(h, n) for h in STREAM_HORIZONS_MS for n in STREAM_TRAIN if STREAM_NAMES is None or n in STREAM_NAMES]
    )


def mdir(h, name):
    return f"{MODEL_DIR}/h{h}/{name}"


def rdir(h):
    return f"{OUT_DIR}/h{h}"


def is_mixed(name):
    return name == "dmix"


def is_stream(name):
    return name in STREAM_TRAIN   # trained on a measured word stream: no delay; scored by exp8 on the recogniser's test stream


def delay_of(name):
    """The constant delay a model was trained at (None for the mixed-delay model)."""
    return None if is_mixed(name) else int(name.split("_")[0][1:])


def eval_delays(name):
    """The delays a model is evaluated at: its own, or every DELAYS_MS for the mixed-delay model."""
    return list(DELAYS_MS) if is_mixed(name) else [delay_of(name)]


def is_cell(name):
    return name[1:].isdigit()   # d<D>: a full model at one constant delay (the fusion head's input)


def train_cmd(out, delay, h, extra=""):
    t = dict(TRAIN)
    smoke = (
        " --max_train_turns 64 --max_val_turns 64 --epochs 1 --bs 8 --amp off"
        if SMOKE
        else ""
    )
    delay_arg = f"--delay_mix {','.join(map(str, MIXED_DELAYS_MS))}" if delay is None else f"--delay_ms {delay}"
    return (
        f"{PY} -m src.tlm.train --out {out} {delay_arg} --vad_json {VAD_JSON} --train_json {TRAIN_JSON} --val_list {VAL_LIST} "
        f"--model {BACKBONE} --horizon_ms {h} --context_turns {CONTEXT_TURNS} --max_len {t['max_len']} --min_turn_s {t['min_turn_s']} "
        f"--bs {t['bs']} --lr {t['lr']} --head_lr {t['head_lr']} --epochs {t['epochs']} --eval_every {t['eval_every']} --patience {t['patience']} "
        f"--num_workers {t['num_workers']} --seed {SEED} --device {DEVICE}"
        + (f" --dialogue_ids {TRAIN_DIALOGUE_IDS}" if TRAIN_DIALOGUE_IDS else "")
        + (f" --select hea --processed {PROCESSED_TRAINDEV}" if SELECT == "hea" else "")
        + f" {extra}{smoke}"
    )


def smoke_ids(path, source, n=3):
    open(path, "w").write("\n".join(open(source).read().split()[:n]) + "\n")
    return f" --ids {path}"


def main():
    stages, _ = settings(globals(), __doc__)
    if SMOKE:  # smoke test: separate model and result dirs, never the real ones
        globals()["MODEL_DIR"] = "output/smoke/tlm"
        globals()["OUT_DIR"] = "output/smoke/results_tlm"
    if SEED:  # a seed replicate lives in its own roots
        globals()["MODEL_DIR"] = f"{MODEL_DIR}_s{SEED}"
        globals()["OUT_DIR"] = f"{OUT_DIR}_s{SEED}"
        print(f"seed replicate {SEED}: MODEL_DIR={MODEL_DIR!r}, OUT_DIR={OUT_DIR!r}")
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    if stage("vad", stages):
        os.makedirs(os.path.dirname(VAD_JSON), exist_ok=True)
        run(
            f"{PY} -m src.tlm.vad_turns --data {TRAIN_JSON} --audio_dir {TRAIN_AUDIO} --out {VAD_JSON} --workers {VAD_WORKERS}"
        )
    if stage("train", stages):
        for h in HORIZONS_MS:
            for d in DELAYS_MS:
                out = mdir(h, f"d{d}")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                run(train_cmd(out, d, h), log=f"{out}.train.log")
                print(
                    open(f"{out}/best_val.json").read()
                    if os.path.exists(f"{out}/best_val.json")
                    else "no best_val.json"
                )
    if stage("ablations", stages):
        for h in ABLATION_HORIZONS_MS:
            for name, extra in ABLATIONS.items():
                out = mdir(h, f"d0_{name}")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                run(train_cmd(out, 0, h, extra), log=f"{out}.train.log")
    if stage("train_mixed", stages) and MIXED_DELAYS_MS:
        for h in HORIZONS_MS:
            out = mdir(h, "dmix")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            run(train_cmd(out, None, h), log=f"{out}.train.log")
    if stage("train_stream", stages):
        for h in STREAM_HORIZONS_MS:
            for name, (stream, clock) in STREAM_TRAIN.items():
                if STREAM_NAMES is not None and name not in STREAM_NAMES:
                    continue
                if SMOKE:   # the smoke run of exp8 writes its streams under output/smoke/
                    stream = stream.replace("output/asr/", "output/smoke/asr/", 1)
                if not os.path.exists(stream):
                    sys.exit(f"train_stream: {stream} missing (exp8 --stages transcribe,align,streams --set \"EVAL_SETS=['traindev']\" with the recogniser variant of {name!r})")
                out = mdir(h, name)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                # --delay_ms 0 is a placeholder: the "own" clock never reads it, the "delay" clock then counts from the arrival
                run(train_cmd(out, 0, h, f"--stream {stream} --stream_clock {clock}"), log=f"{out}.train.log")
                print(open(f"{out}/best_val.json").read() if os.path.exists(f"{out}/best_val.json") else "no best_val.json")
    if stage("evaluate", stages):
        for h, m in models():
            if is_stream(m):   # its test input is the recogniser's stream of the test set: exp8 stage tlm
                print(f"evaluate: {mdir(h, m)} is trained on a recogniser's stream, scored by src/experiments/exp8_streaming_asr.py")
                continue
            if not os.path.exists(f"{mdir(h, m)}/best"):   # e.g. MIXED_DELAYS_MS left at its default in a run that never trained dmix
                print(f"evaluate: {mdir(h, m)}/best missing, skipped (13 Nov 2026: the n800 curve array died here)")
                continue
            res = rdir(h)
            os.makedirs(res, exist_ok=True)
            for delay in eval_delays(m):
                for set_name, ids in EVAL_SETS.items():
                    out = f"{mdir(h, m)}/{set_name}" + (f"_d{delay}" if is_mixed(m) else "")
                    ids_arg = f" --ids {ids}" if ids else ""
                    if SMOKE and not ids:
                        ids_arg = smoke_ids("output/_smoke_ids.txt", "results/selected_50_dialogues.txt")
                    run(
                        f"{PY} -m src.tlm.evaluate --ckpt {mdir(h, m)}/best --delay_ms {delay} --data {TEST_JSON} --processed {PROCESSED_TEST} --horizon_ms {h}{ids_arg} --out {out} --device {DEVICE}{' --reuse_probs' if REUSE_PROBS else ''}",
                        log=f"{out}.eval.log",
                    )
                    for f in glob.glob(f"{out}/epa_metrics_*_h{h}.*"):  # tlm_d<D>[_nowords][_noctx] | tlm_dmix_at<D> -> + _<set>
                        base = os.path.basename(f).replace(f"_h{h}", f"_{set_name}_h{h}")
                        shutil.copy(f, os.path.join(res, base))
                    tag = f"{m}_at{delay}" if is_mixed(m) else m
                    shutil.copy(f"{out}/summary.json", os.path.join(res, f"summary_tlm_{tag}_{set_name}.json"))
            if os.path.exists(f"{mdir(h, m)}/best_val.json"):
                shutil.copy(f"{mdir(h, m)}/best_val.json", os.path.join(res, f"best_val_tlm_{m}.json"))
    if stage("traindev", stages):
        traindev()
    if stage("pack", stages):
        from src.tlm.model import pack_checkpoint

        for h, m in models():
            if not os.path.exists(f"{mdir(h, m)}/best/config.json"):
                print(f"pack: {mdir(h, m)}/best missing, skipped")
                continue
            print(f"{mdir(h, m)}/best: stored as {pack_checkpoint(f'{mdir(h, m)}/best', CKPT_DTYPE)}")
    if stage("loss_curves", stages):
        loss_curves()


def loss_curves():
    """Stage loss_curves: for the default root and every LOSS_CURVE_ROOTS pair, copies each trained model's train_log.jsonl and
    best_val.json from <model dir>/h<H>/<name>/ to <out dir>/h<H>/{train_log,best_val}_<name>.* (cluster side; a laptop has nothing
    to copy) and draws <out dir>/training_loss_curves.png from the copies: one panel per horizon, training loss (solid, mean of the
    last 50 steps) and dev loss (dashed, every dev check) against the step, one colour per model (delay / ablation / dmix / stream),
    an open dot at the selected checkpoint, dotted epoch boundaries; three figures: the cells, the ablations + mixed delay
    (_other), the stream-trained models (_stream).  The human check of every T-LM training (18 Nov 2026): dashed rising
    while solid falls = over-fitting, both still falling at the end = under-training.  The first 100 steps are left out of the y range."""
    import matplotlib.pyplot as plt

    from src.common.plotting import new_figure, save, style_axes

    for model_root, out_root in [(MODEL_DIR, OUT_DIR)] + [r for r in LOSS_CURVE_ROOTS if r[0] != MODEL_DIR]:
        n_copy = 0
        for h, m in models():
            for name, dst in (("train_log.jsonl", f"train_log_{m}.jsonl"), ("best_val.json", f"best_val_{m}.json")):
                src_file = f"{model_root}/h{h}/{m}/{name}"
                if os.path.exists(src_file):
                    os.makedirs(f"{out_root}/h{h}", exist_ok=True)
                    shutil.copy(src_file, f"{out_root}/h{h}/{dst}")
                    n_copy += 1
        logs = sorted(glob.glob(f"{out_root}/h*/train_log_*.jsonl"))
        if not logs:
            print(f"loss_curves: no training logs under {out_root}")
            continue
        by_h = {}   # horizon -> [(model, train_xy, dev_xy, best_step, steps_per_epoch)]
        for p in logs:
            h = int(os.path.basename(os.path.dirname(p))[1:])
            m = os.path.basename(p)[len("train_log_"):-len(".jsonl")]
            ev = []
            for line in open(p):
                try:
                    ev.append(json.loads(line))
                except ValueError:
                    continue
            ev = last_run(ev)
            bv = f"{os.path.dirname(p)}/best_val_{m}.json"
            best = json.load(open(bv)).get("step") if os.path.exists(bv) else None
            spe = next((e.get("steps_per_epoch") for e in ev if e.get("event") == "model"), None)
            by_h.setdefault(h, []).append((m, [(e["step"], e["loss"]) for e in ev if e.get("event") == "train"],
                                           [(e["step"], e["loss"]) for e in ev if e.get("event") == "val" and "step" in e], best, spe))
        hs = sorted(by_h)
        groups = {"": lambda m: re.fullmatch(r"d\d+", m), "_other": lambda m: not re.fullmatch(r"d\d+", m) and not is_stream(m),
                  "_stream": is_stream}   # cells | ablations, dmix | trained on a recogniser's stream
        what = {"": " (one model per delay)", "_other": " (ablations, mixed delay)", "_stream": " (trained on a streaming recogniser's words)"}
        for suffix, keep in groups.items():
          sel = {h: [r for r in by_h[h] if keep(r[0])] for h in hs}
          sel = {h: v for h, v in sel.items() if v}
          if not sel:
              continue
          hs_g = sorted(sel)
          names = sorted({m for v in sel.values() for m, *_ in v})
          colors = {m: plt.rcParams["axes.prop_cycle"].by_key()["color"][i % 10] for i, m in enumerate(names)}
          fig, axes = new_figure(1, len(hs_g), figsize=(2.8 * len(hs_g), 3.6), squeeze=False)
          for ax, h in zip(axes[0], hs_g):
            ys = []
            for m, tr, dev, best, spe in sorted(sel[h]):
                if tr:
                    ax.plot(*zip(*tr), lw=0.9, alpha=0.85, color=colors[m], label=f"{m}: training" if h == hs_g[0] else None)
                    ys += [y for x, y in tr if x >= 100]
                if dev:
                    ax.plot(*zip(*dev), lw=1.1, ls="--", alpha=0.95, color=colors[m], label=f"{m}: dev" if h == hs_g[0] else None)
                    ys += [y for x, y in dev if x >= 100]
                    dx = [x for x, _ in dev]
                    if best in dx:
                        ax.plot(best, dev[dx.index(best)][1], "o", ms=5, color=colors[m], mfc="white")
                if spe:
                    for k in range(1, int(max(x for x, _ in (tr or dev)) // spe) + 1):
                        ax.axvline(k * spe, color="#cccccc", lw=0.5, ls=":")
            if ys:
                lo, hi = min(ys), max(ys)
                ax.set_ylim(lo - 0.08 * (hi - lo + 1e-6), hi + 0.08 * (hi - lo + 1e-6))
            ax.set_title(f"h {h} ms", fontsize=9)
            ax.set_xlabel("step")
            style_axes(ax)
          axes[0][0].set_ylabel("loss (solid = training, dashed = dev)")
          wide = suffix == "_stream"   # long model names: two legend columns are wider than a panel
          axes[0][0].legend(frameon=False, fontsize=6, ncol=1 if wide else 2, loc="upper right" if wide else "best")
          fig.suptitle(f"T-LM trainings of {out_root}{what[suffix]}: training vs dev loss; "
                       f"open dot = selected checkpoint; dotted = epoch boundaries", fontsize=9)
          save(fig, f"{out_root}/training_loss_curves{suffix}.png")
          print(f"loss_curves: {n_copy} log files copied, {sum(len(v) for v in sel.values())} trainings -> {out_root}/training_loss_curves{suffix}.png")


def traindev():
    """Each cell's T-LM over the train/dev dialogues (frame grid = the audio pipeline's train/dev run, exp5), merged
    with its test-set probabilities into merged_frame_probs.pt: the input of the fusion head."""
    import torch

    if not os.path.exists(PROCESSED_TRAINDEV):
        sys.exit(f"traindev: {PROCESSED_TRAINDEV} missing (run exp5 --stages audio_traindev first)")
    for h, m in models():
        if not (is_cell(m) or is_mixed(m)):
            continue  # the fusion head uses the full models only (ablations are not fused)
        out = mdir(h, m)
        ids_arg = smoke_ids("output/_smoke_traindev_ids.txt", TRAIN_IDS) if SMOKE else (f" --ids {TRAINDEV_IDS}" if TRAINDEV_IDS else "")
        for d in eval_delays(m):   # a cell: its own delay; the mixed model: one train/dev pass per evaluation delay
            sub = f"_d{d}" if is_mixed(m) else ""
            run(
                f"{PY} -m src.tlm.evaluate --ckpt {out}/best --delay_ms {d} --data {TRAIN_JSON} --processed {PROCESSED_TRAINDEV} --horizon_ms {h}{ids_arg} --out {out}/traindev{sub} --device {DEVICE}",
                log=f"{out}/traindev{sub}.eval.log",
            )
            te = torch.load(f"{out}/test1000{sub}/frame_probs.pt")
            tr = torch.load(f"{out}/traindev{sub}/frame_probs.pt")
            assert not set(te) & set(tr), "test and train/dev ids overlap"
            torch.save({**te, **tr}, f"{out}/merged_frame_probs{sub}.pt")
            print(f"h={h} {m} d={d}: merged {len(te)} test + {len(tr)} train/dev dialogues -> merged_frame_probs{sub}.pt")


if __name__ == "__main__":
    main()
