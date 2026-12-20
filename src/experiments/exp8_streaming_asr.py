"""exp8 — A real streaming recogniser instead of the dataset transcript

WHAT      Every text result so far reads the dataset's transcript (an OFFLINE recogniser, word times interpolated) delivered
          with one constant delay.  Here Kyutai's streaming recogniser (stt-1b-en_fr, Delayed Streams Modeling, arXiv
          2509.08753; its text stream runs a fixed 0.5 s behind the audio) hears the user channel of the test dialogues and
          we measure: (1) how its words differ from the dataset transcript, (2) WHEN each word arrives -- the per-word delay
          distribution that every T-LM cell replaces by one number --, (3) what the existing T-LMs score on that stream,
          with no retraining, (4) what a T-LM scores that was TRAINED on the recogniser's stream of the train split
          (STREAM_MODELS; the set "traindev" is its training material), and (5) the same for a T-LM trained on the DATASET
          words at the recogniser's arrival times: the control that separates the real word timing from the recogniser's
          words.  (6) Seeds: every T-LM row again from models trained with other seeds (SEEDS), as mean and spread.
          Reasons for the choices: docs/notes/streaming_asr_discussion.md.
HOW       transcribe: src.asr.kyutai_stt, one text token per 80 ms frame on the dialogue's own frame grid, no turn bounds
          given to it -> align: recognised words against the dataset's user words (edit distance, pairs further apart than
          GATE_S never matched, digit strings compared digit by digit) -> delays: for every matched word, arrival minus the
          dataset word end / begin and minus the recogniser's own word start; csv, quantiles, histogram -> streams: two
          measured word streams per set, "timing" (the DATASET words, each at the arrival of its recognised counterpart: the
          timing alone) and "asr" (the recogniser's own words: timing + recognition errors) -> tlm: the T-LMs of MODELS on
          every entry of STREAMS (src.tlm.evaluate --stream) -> tables: HEA at matched ERC, real stream next to constant delay
          -> noloop: the same table on the dialogues in which the recogniser never loops (the stored probabilities re-swept,
          no model) -> figure: HEA by horizon, dataset transcript against the live stream, for both tables.
          The stream-trained T-LM: transcribe / align / delays / streams on the set "traindev" (4,200 train + 500 dev dialogues)
          give src/train/tlm.py (stage train_stream) the recogniser's stream to train on; tlm / tables / noloop / figure then
          carry one more row, that model on the recognised words of the test set.
          A word ARRIVES at the end of the frame in which the recogniser has shown it complete (ARRIVAL); the staleness
          clock of a word is either its own time or (arrival - the scored model's delay), see STREAMS.
          Variants (RESET, LOOP_GUARD): the released recogniser loops to the end of the recording on spelled names and
          dictated numbers in 13 % of the test dialogues; a variant restarts its language model inside the dialogue and
          writes every output to its own folders (suffix "_turnreset" / "_guard<N>").
          Loop flag: align marks every dialogue and every dataset word that lies inside a loop (loop_events); the disagreement
          rate, the delay statistics and the T-LM tables (stage noloop) are given with and without the flagged part.
          A second recogniser (ENGINE = nemo_fc80 / nemo_fc480 / nemo_fc1040, 14 Dec 2026): NVIDIA's cache-aware streaming
          FastConformer with a transducer decoder at three look-aheads, through the sherpa-onnx runtime (src.asr.sherpa_transducer).
          It writes its text chunk by chunk (look-ahead + 80 ms), has no language-model history to restart (RESET / LOOP_GUARD do
          not apply) and runs on CPU cores.  Every stage after transcribe is the same code; its results go to
          results/streaming_asr_<ENGINE>/ and its stream-trained T-LMs are asr_<ENGINE> / timing_<ENGINE>.
          Seeds (SEEDS, 16 Dec 2026): tlm also scores the seed replicates of the T-LMs (src/train/tlm.py --set SEED=s, roots
          output/tlm_s<s>) into <set>/seed<s>/; seeds gives the figure's rows as mean and sd over the seeds and every difference
          of two rows with its smallest and largest value over the seed pairs.  A model without a replicate is left out there.
REQUIRES  the test audio (data/SpokenWOZ*/audio_5700_test, src/setup/prepare_spokenwoz.py), TEST_JSON and PROCESSED_TEST
          (exp1); for "tlm" the checkpoints output/tlm/h<H>/<model>/best (src/train/tlm.py; on the cluster, or pulled).
          The set "traindev": the train/dev audio (prepare_spokenwoz.py --train-audio) and, for "delays", its frame grid
          data/dump_traindev_meta/processed_test.json (exp5 stage audio_traindev).
          transcribe needs a GPU beyond a few dialogues (a laptop CPU runs at ~0.4x real time per stream, Apple's GPU gives
          a wrong stream); every later stage runs on a laptop.
          The second recogniser: the sherpa-onnx package (requirements.txt) and its model folder under data/asr_models/
          (src/setup/setup_streaming_asr.py); no GPU (a laptop core runs at ~4-8x real time per stream).
MODELS    kyutai/stt-1b-en_fr-candle (Hugging Face; = stt-1b-en_fr plus its end-of-turn heads, stored per frame for later);
          sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-{80,480,1040}ms (github.com/k2-fsa/sherpa-onnx, release
          asr-models: the ONNX exports of nvidia/stt_en_fastconformer_hybrid_large_streaming_multi, 114 M, CC-BY-4.0);
          the T-LMs of src/train/tlm.py, unchanged.
OUTPUTS   output/asr/<engine>/<set>/{tokens/<dialogue>.pt, words.json, meta.json}   the recogniser's stream (git-ignored)
          output/asr/<engine>/<set>/{alignment.json, stream_timing.json, stream_asr.json, tlm/...}   intermediates
          results/streaming_asr/<set>/recogniser_vs_dataset.{txt,json}    disagreement with the dataset transcript
          results/streaming_asr/<set>/word_delays.csv                     one row per matched word (the delay distribution; loop flag)
          results/streaming_asr/<set>/delay_distribution.{txt,png}, ..._noloop.png   its quantiles and histogram, last word of a
                                                                          turn apart; all words, and without those inside a loop
          results/streaming_asr/<set>/word_delay_inside_turn[_noloop].png  one panel: the words that are not the last of their turn
          results/streaming_asr/<set>/h<H>/epa_metrics_<tag>_<set>_h<H>.{txt,json}, summary_<tag>_<set>.json   sweep tables
          results/streaming_asr/<set>/tlm_on_real_stream.txt              HEA at matched ERC: constant delay vs real stream
          results/streaming_asr/<set>/noloop/h<H>/..., tlm_on_real_stream_noloop.txt   the same on the dialogues without a loop
          results/streaming_asr/<set>/tlm_on_real_stream[_noloop].png, ..._figure.txt   figure: HEA by horizon at the exact ERC
                                                                          (FIGURE_MODEL, FIGURE_STREAMS) and its plotted values
          results/streaming_asr/<set>/seed<S>/h<H>/...                    the sweep tables of the T-LMs trained with seed S
          results/streaming_asr/<set>/tlm_on_real_stream_seeds.{txt,png}  the figure's rows over the seeds: mean, sd, differences
          output/asr/<engine>/traindev/stream_asr.json                    the recogniser's stream of the train/dev split: the
                                                                          training input of the stream-trained T-LM
RUN       sbatch src/hpc/exp8_transcribe.sbatch                               (cluster, GPU: stage transcribe)
          python src/experiments/exp8_streaming_asr.py --stages align,delays,streams,tlm,tables      (laptop, ~20 min for test50)
          python src/experiments/exp8_streaming_asr.py --stages noloop,figure --set "EVAL_SETS=['test984']"   (laptop, ~1 h; needs
              output/asr/<engine>/<set>/tlm/*/frame_probs.pt and stream_*.json of the tlm run: pull them when it ran on the cluster)
          Smoke: python src/experiments/exp8_streaming_asr.py --set SMOKE=True      (4 dialogues on the CPU, ~20 min)
          The second recogniser: add --set "ENGINE='nemo_fc480'" to every command (smoke: ~2 min); on the cluster
              LOOKAHEAD="80 480 1040" sbatch src/hpc/exp8_asr_cpu.sbatch       (CPU: transcribe,align,delays,streams; the pilot)
          and the full 480 ms result, one job after the other (6.5 h on 8 cores, 3 h, 4 h):
              EXTRA_SET="--set EVAL_SETS=['test984','traindev']" sbatch --time=12:00:00 src/hpc/exp8_asr_cpu.sbatch
              EXTRA_SET="--set STREAM_NAMES=['asr_nemo_fc480','timing_nemo_fc480']" sbatch src/hpc/train_tlm_stream.sbatch
              STAGES=tlm,tables,noloop,figure EXTRA_SET="--set ENGINE='nemo_fc480' --set EVAL_SETS=['test984']" sbatch src/hpc/exp8_transcribe.sbatch
          and the full 80 ms result (15 Dec 2026; 16 cores: ~13 h, then 3 h, 4 h; its tables read d240, the cell next to its delay):
              LOOKAHEAD=80 EXTRA_SET="--set EVAL_SETS=['test984','traindev']" sbatch --time=14:30:00 --cpus-per-task=16 --mem=24G src/hpc/exp8_asr_cpu.sbatch
              EXTRA_SET="--set STREAM_NAMES=['asr_nemo_fc80','timing_nemo_fc80']" sbatch src/hpc/train_tlm_stream.sbatch
              STAGES=tlm,tables,noloop,figure EXTRA_SET="--set ENGINE='nemo_fc80' --set EVAL_SETS=['test984']" sbatch --time=08:00:00 src/hpc/exp8_transcribe.sbatch
          Three seeds (16 Dec 2026; after the seed replicates of src/train/tlm.py, see its RUN), one job per recogniser,
          E = --set LOOP_GUARD=25 | --set ENGINE='nemo_fc480' | --set ENGINE='nemo_fc80' (the last one with --time=10:00:00):
              STAGES=tlm,tables,noloop,figure,seeds EXTRA_SET="E --set EVAL_SETS=['test984'] --set SEEDS=[0,1,2]" sbatch --time=05:00:00 src/hpc/exp8_transcribe.sbatch
          Variant: add --set "RESET='system_turn'" and / or --set LOOP_GUARD=25 to every command of the run
          The stream-trained T-LM (cluster; V = --set LOOP_GUARD=25, the variant it is trained on):
              STAGES=transcribe,align,delays,streams EXTRA_SET="V --set EVAL_SETS=['traindev']" sbatch --time=08:00:00 src/hpc/exp8_transcribe.sbatch
              sbatch src/hpc/train_tlm_stream.sbatch                          (src/train/tlm.py train_stream,pack,loss_curves)
              STAGES=tlm,tables,noloop,figure EXTRA_SET="V --set EVAL_SETS=['test984']" sbatch src/hpc/exp8_transcribe.sbatch
          Smoke of that chain (laptop CPU, ~1 h; needs the first 8 train/dev wavs, 7 train + 1 dev dialogue): this script with
              --set SMOKE=True --set LIMIT=8 --set BATCH=8 V --set "EVAL_SETS=['traindev']" --stages transcribe,align,delays,streams,
              then the train_stream smoke of src/train/tlm.py (its RUN), then this script with --set SMOKE=True V
"""

import collections
import csv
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
from src.common.paths import read_ids  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["transcribe", "align", "delays", "streams", "tlm", "tables", "noloop", "figure", "seeds"]
ENGINE = "kyutai_stt1b"  # the recogniser of this run, a key of ENGINES; its outputs go to output/asr/<ENGINE><variant>/
ENGINES = {
    "kyutai_stt1b": dict(module="src.asr.kyutai_stt", model="kyutai/stt-1b-en_fr-candle"),
    "nemo_fc80": dict(module="src.asr.sherpa_transducer", model="data/asr_models/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms"),
    "nemo_fc480": dict(module="src.asr.sherpa_transducer", model="data/asr_models/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-480ms"),
    "nemo_fc1040": dict(module="src.asr.sherpa_transducer", model="data/asr_models/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-1040ms"),
}  # name -> the module that transcribes and its model.  kyutai_stt1b (the first recogniser, every result up to 14 Dec 2026):
# Kyutai's 1 B model from Hugging Face, text 0.5 s behind the audio; "-candle" carries the same weights plus the 4 end-of-turn
# heads ("semantic VAD"), whose per-frame outputs are stored with the tokens; GPU.  nemo_fc<L> (the second recogniser, Hikmet,
# 14 Dec 2026: is the gain of the stream-trained T-LM specific to Kyutai's model?): NVIDIA's cache-aware streaming FastConformer
# with a transducer decoder at a look-ahead of L ms, the ONNX export run by sherpa-onnx (src/setup/setup_streaming_asr.py fetches
# it); CPU.  Every engine but the first writes its tables to results/streaming_asr_<ENGINE>/ and names its stream-trained
# T-LMs asr_<ENGINE> / timing_<ENGINE> (etag())
SETS = {
    "test50": dict(ids="results/selected_50_dialogues.txt", audio="data/SpokenWOZ/audio_5700_test"),
    "test984": dict(ids="results/selected_984_dialogues.txt", audio="data/SpokenWOZ_full/audio_5700_test"),
    "traindev": dict(ids=None, audio="data/SpokenWOZ_full/audio_5700_train_dev", data="data/SpokenWOZ_full/text_5700_train_dev/data.json",
                     processed="data/dump_traindev_meta/processed_test.json"),
}  # name -> dialogue ids (None = every dialogue of the set's transcript) and the folder with <dialogue>.wav (8 kHz stereo, channel
# 0 = user); a set outside the test split also names its transcript ("data") and its frame grid ("processed").
# "traindev" = the 4,200 train + 500 dev dialogues: what the stream-trained T-LMs (STREAM_MODELS) train and select their checkpoint
# on.  Only transcribe / align / delays / streams apply to it
EVAL_SETS = ["test50"]  # the sets this run handles
ARRIVAL = "confirmed"  # when a recognised word counts as arrived: "confirmed" = the frame AFTER its last piece (the next token
# shows that the word is complete; what a live system can know) or "last_piece" = the frame of its last piece (80 ms earlier)
GATE_S = 3.0  # align: a recognised word and a dataset word further apart than this are never paired (recogniser word start
# against dataset word begin), so a repeated "yes" cannot be matched across turns
SPLIT_DIGITS = True  # align: compare digit strings digit by digit ("561" = "5 6 1": the dataset spells numbers out)
RESET = None  # transcribe: None = one uninterrupted stream per dialogue (the released model as it is).  "system_turn" = restart the
#               recogniser's language model RESET_AFTER_S into every system turn that lasts longer than that: the remedy Kyutai's
#               maintainers suggest for a dialogue system whose recogniser is stuck on its own history (kyutai-labs/unmute issue
#               168).  It uses what a live system knows (when it speaks itself), never the user's turn bounds
RESET_AFTER_S = 1.0  # their "when the TTS has been speaking for > 1 second": a short system backchannel restarts nothing
LOOP_GUARD = None  # transcribe: N = restart a stream that has written more than N text pieces in a row (ours, not Kyutai's; a
#                    normal word has 1-12 pieces, and nearly every token of more than 25 in the first run was a loop)
#               A variant writes to its own folders: output/asr/<ENGINE><suffix>/ and results/streaming_asr<suffix>/, suffix =
#               "_turnreset", "_guard<N>" or both (variant())
LOOP_FRAMES = 50  # align: a recognised token of more than this many frames (4 s) without a word boundary is counted as a LOOP: on a
#                   spelled name or a dictated number the recogniser can repeat a hyphen-joined pattern ("W-A-G-A-M-A-M-A-...") one
#                   piece per frame until the recording ends (13 Dec 2026); a normal word has 1-12 pieces
HORIZONS_MS = [240, 320, 480, 640]  # the horizons of the fusion study
MODELS = ["d480", "d720", "dmix"]  # T-LMs scored on the streams (output/tlm/h<H>/<name>): the two constant-delay cells around
# the recogniser's measured delay (a word's arrival after the dataset's word end, median: Kyutai 594 ms, nemo_fc480 503 ms) and
# the mixed-delay model.  A recogniser with another delay has its own three values of MODELS / DMIX_CLOCK_MS / FIGURE_MODEL in
# _PRESETS below (nemo_fc80: 270 ms on the 984 test dialogues, 290 ms in the 50-dialogue pilot -> d240, d480; nemo_fc1040: 767 ms
# in the pilot -> d720, d960).  nemo_fc80 also reads d0, the simulation's zero-delay cell (16 Dec 2026): its stream-trained T-LM
# scored like that cell in results/tlm, and the comparison belongs into one table, from the same packed checkpoints
DMIX_CLOCK_MS = 480  # the delay the mixed-delay model is scored with (its constant-delay row, and the "delay" clock below)
STREAM_MODELS = {"asr": ("asr", "own"), "timing": ("timing", "delay")}  # the T-LMs TRAINED on this recogniser variant's streams of
# the train split (src/train/tlm.py stage train_stream / STREAM_TRAIN, same recipe as the cells): name (+ the engine and variant
# suffixes: output/tlm/h<H>/asr_guard25, .../asr_nemo_fc480) -> the (stream, clock) it was trained on.  Each is scored on that stream of the test set only (its
# one row of every table) and skipped while its checkpoint does not exist.  "asr" = the recogniser's own words, clock = its word
# start (Hikmet, 13 Dec 2026: "version 2"); "timing" = the DATASET words at the recogniser's arrival times, clock = the arrival
# itself (delay 0), so nothing of the dataset's word times reaches the model (the control of 14 Dec 2026: does version 2 win by
# the real word timing or by the recogniser's words?)
STREAM_TLM_DIR = "output/tlm"  # where that model lives (the smoke run reads the smoke training's folder)
SEEDS = [0]  # tlm / seeds: the training seeds of the T-LMs this run scores.  0 = the models of TLM_DIR / STREAM_TLM_DIR, every
# result up to 16 Dec 2026 (files and folders as they were).  s > 0 = their seed REPLICATES (src/train/tlm.py --set SEED=s: the
# same recipe and data, checkpoints under <root>_s<s>): the same rows, sweep tables in <set>/seed<s>/; a model that has no
# replicate is left out there.  With more than one seed, stage seeds writes the figure's rows as mean and spread over the seeds.
# Hikmet, 16 Dec 2026: three seeds for the stream-trained T-LMs and the cells they are compared with ([0, 1, 2]).  tables /
# noloop / figure stay the seed-0 results
STREAMS = [
    ("dataset", None),
    ("timing", "delay"),
    ("timing", "own"),
    ("asr", "delay"),
]  # (words + arrivals, staleness clock) per evaluation.  "dataset" = dataset words at the model's constant delay (the
# reference row, as in results/tlm); "timing" = dataset words at measured arrivals; "asr" = recognised words at measured
# arrivals.  Clock "delay": a word's staleness counts from (arrival - the model's delay), so it looks exactly as late as in
# training and only its arrival frame is real; "own": from the word's own time (dataset word end / recogniser word start)
ERC_TARGETS = (25, 15, 10)
FIGURE_ERC = 15  # figure: the ONE cost at which the figure compares the streams (the budget of the report's headline figure; Hikmet,
#                  13 Dec 2026: a single ERC point); its txt lists ERC_TARGETS as well
FIGURE_MODEL = "d480"  # figure: the T-LM whose rows are drawn (the constant-delay cell nearest the measured median delay)
FIGURE_STREAMS = [("dataset", None), ("timing", "delay"), ("asr", "delay")]  # figure: the lines, entries of STREAMS
TEST_JSON = "data/SpokenWOZ_full/text_5700_test/data.json"
PROCESSED_TEST = "data/dump_full/spokenwoz/processed_test.json"
TLM_DIR = "output/tlm"
ASR_DIR = "output/asr"
OUT_DIR = "results/streaming_asr"
REUSE_TLM = True  # tlm: skip an evaluation whose summary.json is newer than its stream file (the model, the dataset words and
# the frame labels do not change between runs); False = run every evaluation again
BATCH = 1  # transcribe: dialogues per batch (32 on an A40; ~10 on a laptop CPU, where a step costs about the same for 1 or 10 streams)
WORKERS = 4  # transcribe with a CPU engine (nemo_fc*): processes, one stream each (the cluster job sets its CPU count)
DEVICE = "auto"  # "cuda" / "cpu" / "auto" (the recogniser refuses "mps"; the T-LM evaluation maps auto to cuda / mps / cpu)
LIMIT = None  # transcribe: only the first N dialogues of each set
SMOKE = False  # True: 4 dialogues of test50, one horizon, one model, separate output folders (checks the pipeline, not a result)
# ==================================================================================

PY = sys.executable
_FRAME_MS = 80
_PRESETS = {"ENGINE": {"nemo_fc80": dict(MODELS=["d0", "d240", "d480", "dmix"], DMIX_CLOCK_MS=240, FIGURE_MODEL="d240"),
                       "nemo_fc1040": dict(MODELS=["d720", "d960", "dmix"], DMIX_CLOCK_MS=720, FIGURE_MODEL="d720")},
            "SMOKE": {True: dict(EVAL_SETS=["test50"], LIMIT=4, BATCH=4, HORIZONS_MS=[480], MODELS=["d480"], FIGURE_MODEL="d480",
                                ASR_DIR="output/smoke/asr", OUT_DIR="output/smoke/results_streaming_asr", STREAM_TLM_DIR="output/smoke/tlm")}}
# ENGINE: the constant-delay cells next to that recogniser's measured delay (see MODELS); an explicit --set still wins.  SMOKE last:
# its one model is the figure's model whatever the engine


def variant():
    """Folder suffix of a recogniser variant ("" = the released model as it is)."""
    return ("_turnreset" if RESET else "") + (f"_guard{LOOP_GUARD}" if LOOP_GUARD else "")


def etag():
    """Suffix that names the recogniser in result folders and stream-model names ("" for the first one, so its paths stay)."""
    return "" if ENGINE == "kyutai_stt1b" else f"_{ENGINE}"


def asr_name():
    """The recogniser's model as the table headers name it."""
    return os.path.basename(ENGINES[ENGINE]["model"]) if ENGINES[ENGINE]["model"].startswith("data/") else ENGINES[ENGINE]["model"]


def adir(name):
    return f"{ASR_DIR}/{ENGINE}{variant()}/{name}"


def rdir(name):
    return f"{OUT_DIR}{etag()}{variant()}/{name}"


def run_note(meta):
    """How a recogniser run is described in the table headers (meta.json of its module)."""
    if meta.get("engine") == "sherpa_transducer":
        return f"cpu, sherpa-onnx {meta['sherpa_onnx']}", meta["note"]
    return (f"device {meta['device']}, {meta['dtype']}, torch {meta['torch']}, moshi {meta['moshi']}",
            f"text {meta['delay_s']} s behind the audio; run on {meta['device']}, {meta['dtype']}")


def row_pieces(r, meta):
    """Text pieces of one words.json row (the first recogniser writes one piece per frame: first .. last frame)."""
    return r[4] if meta.get("rows") == "times" else r[3] - r[2] + 1


def restart_note(meta):
    """Header line that names the recogniser variant of a table ([] for the released model as it is)."""
    parts = []
    if meta.get("reset_frames"):
        parts.append(f"{RESET_AFTER_S:g} s into every system turn ({meta['restarts']['turn']} restarts)")
    if meta.get("loop_guard"):
        parts.append(f"after more than {meta['loop_guard']} text pieces in a row ({meta['restarts']['guard']} restarts)")
    return [f"# Recogniser VARIANT {variant()!r}: its language model is restarted " + " and ".join(parts) + "."] if parts else []


def set_data(name):
    """The transcript (SpokenWOZ json) of a set."""
    return SETS[name].get("data", TEST_JSON)


def set_processed(name):
    """The audio pipeline's processed json of a set: its frame grid and VAD turn bounds."""
    return SETS[name].get("processed", PROCESSED_TEST)


def set_ids(name, data):
    """The dialogue ids of a set, in order (its id file, or every dialogue of its transcript)."""
    return read_ids(SETS[name]["ids"]) if SETS[name]["ids"] else list(data)


def load_set(name):
    """-> (ids with a transcript, dataset dialogues, {dialogue: recognised words}, recogniser meta)."""
    words = json.load(open(f"{adir(name)}/words.json"))
    data = json.load(open(set_data(name)))
    ids = [k for k in set_ids(name, data) if k in words and k in data]
    return ids, data, words, json.load(open(f"{adir(name)}/meta.json"))


def ref_words(dlg):
    """The dataset's user words in order: turn index, position in the turn, word, begin / end time (ms)."""
    from src.asr.align import key
    out = []
    for i, t in enumerate(dlg["log"]):
        if t.get("tag") != "user":
            continue
        ws = [(w["Word"].strip().lower(), int(w["BeginTime"]), int(w["EndTime"])) for w in t["words"] if w["Word"].strip()]
        out += [dict(turn=i, pos=p, n=len(ws), word=w, key=key(w), begin_ms=b, end_ms=e) for p, (w, b, e) in enumerate(ws)]
    return out


def hyp_words(raw, meta):
    """words.json rows -> the recogniser's words with the two times a live system has: own_ms = the recogniser's word start and
    arrival_ms = the end of the frame in which the word has arrived (ARRIVAL).  Rows of the first recogniser are frames, [text,
    boundary, first, last]: own = the frame after its boundary token minus the stream delay, as in Kyutai's timestamp script,
    arrival = the frame of the last piece or the one after it.  Rows of a "times" engine (meta["rows"], src.asr.sherpa_transducer)
    carry the times themselves: [text, own_ms, last_ms, confirmed_ms, pieces].  Punctuation-only words are dropped; a hyphenated
    token becomes its parts, all with the token's times ("four-star" -> four, star: the dataset writes them apart)."""
    from src.asr.align import clean, key, split_compound
    out = []
    for r in raw:
        if meta.get("rows") == "times":
            text, own, arrival = r[0], r[1], r[3] if ARRIVAL == "confirmed" else r[2]
        else:
            text, boundary, first, last = r
            own = max(0, round(((boundary + 1) if boundary >= 0 else first) * _FRAME_MS - meta["delay_s"] * 1000))
            arrival = (last + (1 if ARRIVAL == "confirmed" else 0) + 1) * _FRAME_MS
        for part in split_compound(text):
            c = clean(part)
            if key(c):
                out.append(dict(word=c, key=key(c), own_ms=own, arrival_ms=arrival, pieces=row_pieces(r, meta)))
    return out


def units(words):
    """[(comparison unit, word index)]: one unit per word, a digit string as one unit per digit (SPLIT_DIGITS)."""
    out = []
    for i, w in enumerate(words):
        k = w["key"]
        if not k:
            continue
        out += [(c, i) for c in k] if SPLIT_DIGITS and len(k) > 1 and k.isdigit() else [(k, i)]
    return out


def user_spans(ref):
    """[(turn_idx, first word begin, last word end)] in seconds, one per user turn with words, in time order."""
    spans = {}
    for w in ref:
        a, b = spans.get(w["turn"], (w["begin_ms"], w["end_ms"]))
        spans[w["turn"]] = (min(a, w["begin_ms"]), max(b, w["end_ms"]))
    return sorted(((t, a / 1000.0, b / 1000.0) for t, (a, b) in spans.items()), key=lambda s: s[1])


def loop_events(raw, resets, meta):
    """Where the recogniser looped in one dialogue, on the audio clock: [{"start_ms", "end_ms", "kind"}].  kind "token" = a token
    of more than LOOP_FRAMES frames without a word boundary, from its own start to its last piece; kind "guard" = a restart by
    the loop guard, the pieces in a row that triggered it.  THE loop flag: align marks every dialogue and every dataset word
    with it, and every later statistic is given with and without the flagged part (Hikmet, 13 Dec 2026)."""
    if meta.get("rows") == "times":   # a word of more than LOOP_FRAMES pieces, should one ever appear; no restarts exist
        return sorted((dict(start_ms=r[1], end_ms=r[2], kind="token") for r in raw if r[4] > LOOP_FRAMES), key=lambda e: e["start_ms"])
    d = meta["delay_s"] * 1000
    ev = [dict(start_ms=max(0, round(((b + 1) if b >= 0 else f) * _FRAME_MS - d)), end_ms=round((l + 1) * _FRAME_MS - d), kind="token")
          for _, b, f, l in raw if l - f + 1 > LOOP_FRAMES]
    n = meta.get("loop_guard") or 0
    ev += [dict(start_ms=max(0, round((st - n - 1) * _FRAME_MS - d)), end_ms=round(st * _FRAME_MS - d), kind="guard")
           for st, kind in resets if kind == "guard"]
    return sorted(ev, key=lambda e: e["start_ms"])


# ----------------------------------------------------------------------------- transcribe (GPU)
def reset_frames(name):
    """<adir>/reset_frames.json for RESET = "system_turn": per dialogue the steps RESET_AFTER_S into every system turn that lasts
    longer than that (the dataset times of the system's first and last word of the turn)."""
    data = json.load(open(set_data(name)))
    out = {}
    for k in set_ids(name, data):
        steps = []
        for t in data.get(k, {}).get("log", []):
            ws = [w for w in t["words"] if w["Word"].strip()] if t.get("tag") == "system" else []
            if ws and int(ws[-1]["EndTime"]) - int(ws[0]["BeginTime"]) > RESET_AFTER_S * 1000:
                steps.append(math.ceil((int(ws[0]["BeginTime"]) + RESET_AFTER_S * 1000) / _FRAME_MS))
        out[k] = sorted(set(steps))
    os.makedirs(adir(name), exist_ok=True)
    json.dump(out, open(f"{adir(name)}/reset_frames.json", "w"))
    return f"{adir(name)}/reset_frames.json"


def transcribe():
    assert RESET in (None, "system_turn"), RESET
    e = ENGINES[ENGINE]
    for name in EVAL_SETS:
        s = SETS[name]
        cmd = f"{PY} -m {e['module']} --audio_dir {s['audio']}" + (f" --ids {s['ids']}" if s["ids"] else "") + f" --out {adir(name)}" + (f" --limit {LIMIT}" if LIMIT else "")
        if e["module"] == "src.asr.kyutai_stt":
            run(cmd + f" --repo {e['model']} --batch {BATCH} --device {DEVICE}"
                + (f" --reset_frames {reset_frames(name)}" if RESET else "") + (f" --loop_guard {LOOP_GUARD}" if LOOP_GUARD else ""))
        else:
            assert not RESET and not LOOP_GUARD, "RESET / LOOP_GUARD restart Kyutai's language model; this engine has none"
            assert os.path.exists(f"{e['model']}/encoder.onnx"), f"{e['model']} missing: python src/setup/setup_streaming_asr.py --lookahead {ENGINE[len('nemo_fc'):]}"
            run(cmd + f" --model {e['model']} --workers {WORKERS}")


# ----------------------------------------------------------------------------- align
def align_set(name):
    """Recognised against dataset user words, one alignment per dialogue -> <adir>/alignment.json (per dataset word: status
    match / sub / del, the arrival of its recognised counterpart and the LOOP FLAG; per recognised word: its turn and whether it
    was paired; per dialogue: its loop events) and results/.../recogniser_vs_dataset.{txt,json}.  A dataset word is INSIDE A LOOP
    when it is spoken while a loop event lasts (loop_events) or is paired with a loop token."""
    from src.asr.align import FILLERS, align, turn_cuts, turn_of
    ids, data, words, meta = load_set(name)
    resets = json.load(open(f"{adir(name)}/resets.json")) if os.path.exists(f"{adir(name)}/resets.json") else {}
    out, tot = {}, collections.Counter()
    loops, tot_noloop = [], collections.Counter()
    subs, dels, inss, per_dlg = collections.Counter(), collections.Counter(), collections.Counter(), []
    for k in ids:
        ref, hyp = ref_words(data[k]), hyp_words(words[k], meta)
        ru, hu = units(ref), units(hyp)
        pairs = align([u for u, _ in ru], [u for u, _ in hu], [ref[i]["begin_ms"] / 1000.0 for _, i in ru],
                      [hyp[j]["own_ms"] / 1000.0 for _, j in hu], GATE_S)
        c = collections.Counter()
        exact, paired = collections.defaultdict(list), collections.defaultdict(list)   # ref word -> recognised word indices
        hyp_paired = set()
        for a, b in pairs:
            if a is None:
                c["ins"] += 1; inss[hyp[hu[b][1]]["word"]] += 1
            elif b is None:
                c["del"] += 1; dels[ref[ru[a][1]]["word"]] += 1
            else:
                i, j = ru[a][1], hu[b][1]
                paired[i].append(j); hyp_paired.add(j)
                if ru[a][0] == hu[b][0]:
                    c["match"] += 1; exact[i].append(j)
                else:
                    c["sub"] += 1; subs[(ref[i]["word"], hyp[j]["word"])] += 1
        n_units = collections.Counter(i for _, i in ru)
        ev = loop_events(words[k], resets.get(k, []), meta)
        for i, w in enumerate(ref):
            js = paired.get(i, [])
            w["status"] = "skip" if not w["key"] else ("del" if not js else ("match" if len(exact.get(i, [])) == n_units[i] else "sub"))
            w["loop"] = any(e["start_ms"] <= w["begin_ms"] <= e["end_ms"] for e in ev) or any(hyp[j]["pieces"] > LOOP_FRAMES for j in js)
            if js:   # a word spread over several recognised words (a digit string) has arrived when the last one has
                w["arrival_ms"] = max(hyp[j]["arrival_ms"] for j in js)
                w["own_ms"] = min(hyp[j]["own_ms"] for j in js)
                w["pieces"] = sum(hyp[j]["pieces"] for j in sorted(set(js)))
        spans = user_spans(ref)
        cuts = turn_cuts(spans)
        for j, w in enumerate(hyp):
            w["turn"] = turn_of(w["own_ms"] / 1000.0, spans, cuts) if spans else -1
            w["paired"] = j in hyp_paired
        out[k] = {"ref": ref, "hyp": hyp, "loops": ev}
        if not ev:
            tot_noloop.update(c)
        else:
            loops.append(dict(dialogue=k, start_ms=ev[0]["start_ms"], events=len(ev), frames=max(row_pieces(r, meta) for r in words[k]),
                              to_the_end=bool(words[k]) and row_pieces(words[k][-1], meta) > LOOP_FRAMES,
                              words_inside=sum(1 for w in ref if w["key"] and w["loop"])))
        n_ref = c["match"] + c["sub"] + c["del"]
        per_dlg.append(100.0 * (c["sub"] + c["del"] + c["ins"]) / max(n_ref, 1))
        tot.update(c)
    json.dump(out, open(f"{adir(name)}/alignment.json", "w"))
    n_ref = tot["match"] + tot["sub"] + tot["del"]
    rate = 100.0 * (tot["sub"] + tot["del"] + tot["ins"]) / max(n_ref, 1)
    from src.asr.align import key as _key
    n_fill = sum(n for w, n in dels.items() if _key(w) in FILLERS)
    n_fill_ins = sum(n for w, n in inss.items() if _key(w) in FILLERS)
    n_fill_ref = sum(1 for d in out.values() for w in d["ref"] if w["key"] in FILLERS)
    rate_nofill = 100.0 * (tot["sub"] + tot["del"] + tot["ins"] - n_fill - n_fill_ins) / max(n_ref - n_fill_ref, 1)
    per_dlg.sort()
    n_w = collections.Counter(w["status"] for d in out.values() for w in d["ref"])
    n_hyp = sum(len(d["hyp"]) for d in out.values())
    n_keyed = sum(1 for d in out.values() for w in d["ref"] if w["key"])
    n_after = sum(l["words_inside"] for l in loops)
    n_ref_nl = tot_noloop["match"] + tot_noloop["sub"] + tot_noloop["del"]
    rate_nl = 100.0 * (tot_noloop["sub"] + tot_noloop["del"] + tot_noloop["ins"]) / max(n_ref_nl, 1)
    os.makedirs(rdir(name), exist_ok=True)
    summary = {"set": name, "dialogues": len(ids), "recogniser": meta, "gate_s": GATE_S, "split_digits": SPLIT_DIGITS,
               "units": {"reference": n_ref, "match": tot["match"], "substitution": tot["sub"], "deletion": tot["del"], "insertion": tot["ins"]},
               "disagreement_pct": round(rate, 2), "disagreement_without_hesitations_pct": round(rate_nofill, 2),
               "hesitations": {"in_dataset": n_fill_ref, "missing": n_fill, "extra": n_fill_ins},
               "per_dialogue_pct": {"min": round(per_dlg[0], 1), "median": round(per_dlg[len(per_dlg) // 2], 1), "max": round(per_dlg[-1], 1)},
               "dataset_words": dict(n_w), "recognised_words": n_hyp,
               "loops": {"loop_frames": LOOP_FRAMES, "dialogues": len(loops), "to_the_end": sum(l["to_the_end"] for l in loops),
                         "dataset_words_inside": n_after, "dataset_words": n_keyed,
                         "disagreement_without_loop_dialogues_pct": round(rate_nl, 2), "list": loops}}
    json.dump(summary, open(f"{rdir(name)}/recogniser_vs_dataset.json", "w"), indent=2)
    L = [f"# exp8 align: {asr_name()} against the dataset transcript, user channel, set {name} ({len(ids)} dialogues).",
         "# The dataset transcript is itself an OFFLINE recogniser's output, so this is a disagreement rate, not a word error rate.",
         f"# Words: lower case, punctuation removed, hyphenated tokens split, number words as digits; digit strings compared digit by digit ({SPLIT_DIGITS});",
         f"# pairs further apart than {GATE_S} s never matched.",
         f"# src/experiments/exp8_streaming_asr.py --stages align   (recogniser run: {run_note(meta)[0]})",
         *restart_note(meta),
         "",
         f"dataset units (words, digits one by one)   {n_ref}",
         f"  matched                                  {tot['match']}  ({100.0 * tot['match'] / max(n_ref, 1):.1f} %)",
         f"  substituted                              {tot['sub']}  ({100.0 * tot['sub'] / max(n_ref, 1):.1f} %)",
         f"  missing in the recogniser (deletions)    {tot['del']}  ({100.0 * tot['del'] / max(n_ref, 1):.1f} %)",
         f"extra recogniser units (insertions)        {tot['ins']}  ({100.0 * tot['ins'] / max(n_ref, 1):.1f} % of the dataset units)",
         f"disagreement = (sub + del + ins) / dataset {rate:.1f} %   per dialogue: min {per_dlg[0]:.1f}, median {per_dlg[len(per_dlg) // 2]:.1f}, max {per_dlg[-1]:.1f}",
         f"  of which hesitation sounds ({', '.join(sorted(FILLERS)[:5])}, ...): {n_fill} missing + {n_fill_ins} extra; without them {rate_nofill:.1f} %",
         f"dataset words: {sum(n_w.values())} ({', '.join(f'{k} {v}' for k, v in sorted(n_w.items()))}); recognised words: {n_hyp}",
         "",
         f"recogniser loops (one token of more than {LOOP_FRAMES} frames = {LOOP_FRAMES * _FRAME_MS / 1000:.0f} s without a word boundary: a spelled name or a dictated number",
         "repeated one piece per frame; or a restart by the loop guard.  The list is in the json; alignment.json flags every dataset word)",
         f"  dialogues with a loop                    {len(loops)} of {len(ids)}  ({100.0 * len(loops) / max(len(ids), 1):.1f} %); "
         f"the loop is the recogniser's last token of the recording in {sum(l['to_the_end'] for l in loops)}",
         f"  dataset words inside a loop              {n_after} of {n_keyed}  ({100.0 * n_after / max(n_keyed, 1):.1f} %): spoken while one lasts, or paired with its token",
         f"  disagreement in the {len(ids) - len(loops)} dialogues without a loop   {rate_nl:.1f} %",
         "",
         "most frequent substitutions (dataset -> recogniser):  " + ", ".join(f"{a} -> {b} ({n})" for (a, b), n in subs.most_common(15)),
         "most frequent deletions (dataset words the recogniser lacks):  " + ", ".join(f"{w} ({n})" for w, n in dels.most_common(15)),
         "most frequent insertions (recogniser words the dataset lacks):  " + ", ".join(f"{w} ({n})" for w, n in inss.most_common(15))]
    open(f"{rdir(name)}/recogniser_vs_dataset.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ----------------------------------------------------------------------------- delays
def quantiles(v):
    import numpy as np
    v = np.asarray(v, dtype=float)
    return [len(v)] + ([float(np.mean(v)), float(np.std(v))] + [float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)] if len(v) else [float("nan")] * 7)


def delays_set(name):
    """The per-word delay distribution: one csv row per dataset word with an exactly matching recognised word (column `loop` =
    align's loop flag); quantile table and histogram, the last word of a turn apart (it is the one the end-of-turn decision
    waits for).  Everything twice: all words, and without the words / turns inside a recogniser loop (..._noloop.png)."""
    import numpy as np
    from src.common.plotting import BLUE, ORANGE, new_figure, save, style_axes
    from src.tlm.data import vad_from_processed
    ids, data, words, meta = load_set(name)
    al = json.load(open(f"{adir(name)}/alignment.json"))
    processed = json.load(open(set_processed(name)))
    vad, _ = vad_from_processed(processed, data, ids)
    rows, last_seen = [], {False: collections.Counter(), True: collections.Counter()}   # key: without loop turns?
    for k in ids:
        bounds = {v["turn_idx"]: v for v in vad.get(k, [])}
        loop_turns = {w["turn"] for w in al[k]["ref"] if w.get("loop")}
        for w in al[k]["ref"]:
            last = w["pos"] == w["n"] - 1
            b = bounds.get(w["turn"])
            if last and b is not None:   # per scored turn: does its last word ever arrive before the turn is over?
                for clean in ((False, True) if w["turn"] not in loop_turns else (False,)):
                    c = last_seen[clean]
                    c["turns"] += 1
                    if w["status"] == "match":
                        c["matched"] += 1
                        for h in HORIZONS_MS:
                            c[f"before_window_{h}"] += w["arrival_ms"] <= b["vad_end_s"] * 1000 - h
                        c["before_end"] += w["arrival_ms"] <= b["vad_end_s"] * 1000
            if w["status"] != "match":
                continue
            rows.append(dict(dialogue=k, turn=w["turn"], pos=w["pos"], n_words=w["n"], word=w["word"], begin_ms=w["begin_ms"], end_ms=w["end_ms"],
                             own_ms=w["own_ms"], arrival_ms=w["arrival_ms"], pieces=w["pieces"], last_in_turn=int(last),
                             delay_end_ms=w["arrival_ms"] - w["end_ms"], delay_begin_ms=w["arrival_ms"] - w["begin_ms"],
                             delay_own_ms=w["arrival_ms"] - w["own_ms"], own_minus_begin_ms=w["own_ms"] - w["begin_ms"],
                             after_turn_end_ms=round(w["arrival_ms"] - b["vad_end_s"] * 1000) if (last and b is not None) else "",
                             loop=int(bool(w.get("loop")))))
    os.makedirs(rdir(name), exist_ok=True)
    with open(f"{rdir(name)}/word_delays.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)

    def select(rs):
        return {"arrival - dataset word END, all words": [r["delay_end_ms"] for r in rs],
                "  ... last word of a turn": [r["delay_end_ms"] for r in rs if r["last_in_turn"]],
                "  ... other words": [r["delay_end_ms"] for r in rs if not r["last_in_turn"]],
                "arrival - dataset word BEGIN, all words": [r["delay_begin_ms"] for r in rs],
                "arrival - recogniser's own word start": [r["delay_own_ms"] for r in rs],
                "recogniser word start - dataset word begin": [r["own_minus_begin_ms"] for r in rs],
                "last word: arrival - acoustic (VAD) turn end": [r["after_turn_end_ms"] for r in rs if r["after_turn_end_ms"] != ""]}

    def block(sel, c):
        B = [f"{'ms':46s} |      n |   mean |     sd |     5% |    25% | median |    75% |    95%"]
        for label, v in sel.items():
            q = quantiles(v)
            B.append(f"{label:46s} | {q[0]:6d} | " + " | ".join(f"{x:6.0f}" for x in q[1:]))
        t = max(c["turns"], 1)
        B += ["", f"scored user turns: {c['turns']}; last word matched by the recogniser: {c['matched']} ({100.0 * c['matched'] / t:.1f} %)",
              f"  last word arrives before the acoustic turn end: {c['before_end']} ({100.0 * c['before_end'] / t:.1f} % of the turns)"]
        return B + [f"  last word arrives before the {h} ms label window opens: {c[f'before_window_{h}']} ({100.0 * c[f'before_window_{h}'] / t:.1f} %)" for h in HORIZONS_MS]

    def figure(sel, path, what):
        fig, axes = new_figure(1, 2, figsize=(11, 3.8))
        bins = np.arange(-800, 2001, 80)
        a = np.array(sel["  ... other words"]); b = np.array(sel["  ... last word of a turn"])
        axes[0].hist(np.clip(a, bins[0], bins[-1]), bins=bins, color=BLUE, alpha=0.75, label=f"words inside a turn (n = {len(a)})", weights=np.full(len(a), 100.0 / max(len(a), 1)))
        axes[0].hist(np.clip(b, bins[0], bins[-1]), bins=bins, color=ORANGE, alpha=0.6, label=f"last word of a turn (n = {len(b)})", weights=np.full(len(b), 100.0 / max(len(b), 1)))
        axes[0].set_xlabel("arrival minus the dataset word end (ms)"); axes[0].set_ylabel("% of words"); axes[0].legend(frameon=False, fontsize=8)
        c = np.array(sel["last word: arrival - acoustic (VAD) turn end"])
        axes[1].hist(np.clip(c, bins[0], bins[-1]), bins=bins, color=ORANGE, alpha=0.75, weights=np.full(len(c), 100.0 / max(len(c), 1)))
        axes[1].axvline(0, color="#52514e", lw=0.8, ls=":")
        axes[1].set_xlabel("last word: arrival minus the acoustic turn end (ms)"); axes[1].set_ylabel("% of turns")
        for ax in axes:
            style_axes(ax)
        fig.suptitle(f"When the streaming recogniser's words arrive ({name}, {what}; 80 ms bins, tails clipped)", fontsize=10)
        save(fig, path)

    def figure_words(rs, path):
        """One plain panel: arrival minus dataset word end for the words that are NOT the last of their turn (the last word has its
        own distribution: the dataset pads the end of a segment), with the median.  The x axis stops at -480 / 2,000 ms (about 3 %
        of the words lie outside; the bars are % of ALL words); the quantiles and the word count are in delay_distribution.txt,
        row "other words".  The texts are kept short (Hikmet, 14 Dec 2026): delay = arrival minus the dataset word end; the
        title gives neither the number of dialogues nor whether the words inside a loop are left out (file name: _noloop)."""
        v = np.array([r["delay_end_ms"] for r in rs if not r["last_in_turn"]], dtype=float)
        lo, hi, med = -480, 2000, float(np.median(v))
        fig, ax = new_figure(figsize=(6.4, 4.0))
        inside = v[(v >= lo) & (v <= hi)]
        ax.hist(inside, bins=np.arange(lo, hi + 1, 80), color=BLUE, alpha=0.8, weights=np.full(len(inside), 100.0 / len(v)))
        ax.axvline(med, color="#0b0b0b", lw=1.2, ls="--", label=f"median {med:.0f} ms")
        ax.set_xlim(lo, hi); ax.set_xlabel("delay after word end (ms)"); ax.set_ylabel("% of words")
        ax.legend(frameon=False, fontsize=9, loc="upper right"); style_axes(ax)
        ax.set_title("Streaming ASR word delay", fontsize=9.5)
        fig.tight_layout(); fig.savefig(path, facecolor=fig.get_facecolor(), dpi=200); plt.close(fig)

    import matplotlib.pyplot as plt
    clean = [r for r in rows if not r["loop"]]
    L = [f"# exp8 delays: when the words of {asr_name()} arrive, set {name} ({len(ids)} dialogues, {len(rows)} dataset words with an exactly matching recognised word).",
         f"# arrival = end of the frame in which the word has arrived (ARRIVAL = {ARRIVAL!r}); 80 ms frames; dataset word times are interpolated inside a segment",
         "# (exp0), the acoustic turn end is the VAD bound every metric uses.  One row per word: word_delays.csv.",
         "# src/experiments/exp8_streaming_asr.py --stages delays",
         *restart_note(meta),
         "",
         *block(select(rows), last_seen[False]),
         "",
         f"## WITHOUT LOOPS: the {len(clean)} matched words outside a recogniser loop (csv column loop = 0) and the turns without a word inside one",
         *block(select(clean), last_seen[True])]
    open(f"{rdir(name)}/delay_distribution.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    figure(select(rows), f"{rdir(name)}/delay_distribution.png", f"{len(ids)} dialogues")
    figure(select(clean), f"{rdir(name)}/delay_distribution_noloop.png", f"{len(ids)} dialogues, words inside a recogniser loop left out")
    figure_words(rows, f"{rdir(name)}/word_delay_inside_turn.png")
    figure_words(clean, f"{rdir(name)}/word_delay_inside_turn_noloop.png")


# ----------------------------------------------------------------------------- streams
def streams_set(name):
    """<adir>/stream_asr.json and stream_timing.json in the format of src.tlm.data.build_examples(stream=...).
    asr: the recognised words of each user turn (a word belongs to the turn on whose side of the gap middle its start falls),
    [word, recogniser word start, arrival]; earlier user turns enter the context as recognised.
    timing: the DATASET words, [word, dataset word end, arrival of its recognised counterpart]; a word the recogniser missed
    takes the delay of the previous paired word of its turn (else the next one, else the set's median delay); arrivals are made
    non-decreasing inside a turn.  Context = dataset words."""
    import numpy as np
    ids, data, words, meta = load_set(name)
    al = json.load(open(f"{adir(name)}/alignment.json"))
    med = float(np.median([w["arrival_ms"] - w["end_ms"] for k in ids for w in al[k]["ref"] if "arrival_ms" in w]))
    asr = {"name": "asr", "streams": {}, "context": {}}
    tim = {"name": "timing", "streams": {}}
    n_fill = n_ref = 0
    for k in ids:
        s, c = collections.defaultdict(list), collections.defaultdict(list)
        for w in al[k]["hyp"]:
            s[str(w["turn"])].append([w["word"], w["own_ms"], w["arrival_ms"]]); c[str(w["turn"])].append(w["word"])
        asr["streams"][k], asr["context"][k] = dict(s), dict(c)
        turns = collections.defaultdict(list)
        for w in al[k]["ref"]:
            turns[w["turn"]].append(w)
        t_out = {}
        for i, ws in turns.items():
            d = [w["arrival_ms"] - w["end_ms"] if "arrival_ms" in w else None for w in ws]
            for j in range(len(ws)):
                n_ref += 1
                if d[j] is None:
                    n_fill += 1
                    prev = next((d[x] for x in range(j - 1, -1, -1) if d[x] is not None), None)
                    nxt = next((d[x] for x in range(j + 1, len(ws)) if d[x] is not None), None)
                    d[j] = prev if prev is not None else (nxt if nxt is not None else med)
            arr, cur = [], 0
            for w, dj in zip(ws, d):
                cur = max(cur, w["end_ms"] + dj); arr.append(cur)
            t_out[str(i)] = [[w["word"], w["end_ms"], a] for w, a in zip(ws, arr)]
        tim["streams"][k] = t_out
    json.dump(asr, open(f"{adir(name)}/stream_asr.json", "w"))
    json.dump(tim, open(f"{adir(name)}/stream_timing.json", "w"))
    print(f"streams [{name}]: {len(ids)} dialogues; timing stream: {n_fill} of {n_ref} dataset words had no recognised counterpart "
          f"and took a neighbour's delay (set median {med:.0f} ms)")


# ----------------------------------------------------------------------------- tlm
def stream_models():
    """{name: (stream, clock)} of the T-LMs trained on this recogniser variant's streams."""
    return {n + etag() + variant(): sc for n, sc in STREAM_MODELS.items()}


def model_streams(m):
    """The (stream, clock) rows of a model: every entry of STREAMS for the T-LMs trained on the dataset words at a constant
    delay, the one stream it was trained on (with its clock) for a stream-trained one."""
    return [stream_models()[m]] if m in stream_models() else STREAMS


def models():
    return list(MODELS) + list(stream_models())


def ckpt_of(h, m, seed=0):
    """The checkpoint of a T-LM; a seed replicate lives under <root>_s<seed> (src/train/tlm.py SEED)."""
    root = STREAM_TLM_DIR if m in stream_models() else TLM_DIR
    return f"{root}_s{seed}/h{h}/{m}/best" if seed else f"{root}/h{h}/{m}/best"


def sdir(name, seed):
    """Where the sweep tables of a training seed go (seed 0: the set's folder, as before)."""
    return f"{rdir(name)}/seed{seed}" if seed else rdir(name)


def model_delay(m):
    """The delay a model is scored with (a stream-trained model has none: 0 is a placeholder its "own" clock never reads, and
    with it the "delay" clock counts from the arrival itself)."""
    return 0 if m in stream_models() else (DMIX_CLOCK_MS if m == "dmix" else int(m[1:]))


def tag_of(m, stream, clock):
    """The table tag src.tlm.evaluate writes for this evaluation."""
    base = f"tlm_dmix_at{DMIX_CLOCK_MS}" if m == "dmix" else f"tlm_{m}"
    return base + ("" if stream == "dataset" else f"_{stream}{clock[0]}")


def tlm_set(name):
    """The T-LMs of MODELS over every (stream, clock) of STREAMS, and every stream-trained T-LM over the stream it was trained
    on, through src.tlm.evaluate; tables copied to results/.  Once per training seed of SEEDS: a seed replicate is read from its
    own checkpoint root and written to <set>/seed<s>/ (working folder tlm_s<s>); a model without a replicate is left out there."""
    ids_file = SETS[name]["ids"]
    if LIMIT or not ids_file:   # the transcribed subset only / a set without an id file
        ids_file, ids = f"{adir(name)}/ids.txt", "\n".join(load_set(name)[0]) + "\n"
        if not os.path.exists(ids_file) or open(ids_file).read() != ids:
            open(ids_file, "w").write(ids)
    for seed in SEEDS:
        work = f"{adir(name)}/tlm" + (f"_s{seed}" if seed else "")
        for h in HORIZONS_MS:
            os.makedirs(f"{sdir(name, seed)}/h{h}", exist_ok=True)
            os.makedirs(f"{work}/h{h}", exist_ok=True)
            for m in models():
                ckpt = ckpt_of(h, m, seed)
                if not os.path.exists(f"{ckpt}/config.json"):
                    if m in stream_models():
                        print(f"tlm: {ckpt} missing: no T-LM {m} has been trained on this recogniser variant's stream yet (src/train/tlm.py --stages train_stream), row skipped")
                        continue
                    if seed:
                        print(f"tlm: {ckpt} missing: {m} has no seed-{seed} replicate (src/train/tlm.py --set SEED={seed}), left out")
                        continue
                    sys.exit(f"tlm: {ckpt} missing (the T-LM checkpoints live on the cluster: pull output/tlm/h{h}/{m}/best/)")
                cfg = json.load(open(f"{ckpt}/config.json"))
                assert cfg.get("seed", 0) == seed, (ckpt, cfg.get("seed"))   # the root holds the models of that seed
                if m in stream_models():   # scored on the stream and with the clock it was trained with
                    stream, clock = stream_models()[m]
                    assert os.path.basename(cfg.get("stream") or "") == f"stream_{stream}.json" and cfg.get("stream_clock") == clock, (ckpt, cfg.get("stream"), cfg.get("stream_clock"))
                for stream, clock in model_streams(m):
                    out = f"{work}/h{h}/{m}_{stream}{clock or ''}"
                    sfile = None if stream == "dataset" else f"{adir(name)}/stream_{stream}.json"
                    done = f"{out}/summary.json"
                    fresh = os.path.exists(done) and all(os.path.getmtime(f) < os.path.getmtime(done) for f in (sfile, ids_file, f"{ckpt}/model.pt") if f)
                    if REUSE_TLM and fresh:
                        print(f"tlm: {out} is up to date, kept")
                    else:
                        run(f"{PY} -m src.tlm.evaluate --ckpt {ckpt} --delay_ms {model_delay(m)} --data {set_data(name)} --processed {set_processed(name)} "
                            f"--horizon_ms {h} --ids {ids_file} --out {out} --device {DEVICE}"
                            + ("" if sfile is None else f" --stream {sfile} --stream_clock {clock}"), log=f"{out}.eval.log")
                    tag = tag_of(m, stream, clock)
                    for f in glob.glob(f"{out}/epa_metrics_{tag}_h{h}.*"):
                        shutil.copy(f, f"{sdir(name, seed)}/h{h}/" + os.path.basename(f).replace(f"_h{h}", f"_{name}_h{h}"))
                    shutil.copy(f"{out}/summary.json", f"{sdir(name, seed)}/h{h}/summary_{tag}_{name}.json")


# ----------------------------------------------------------------------------- tables
_STREAM_LABEL = {("dataset", None): "dataset words, constant delay (reference)",
                ("timing", "delay"): "dataset words, measured arrival",
                ("timing", "own"): "dataset words, measured arrival, real lateness shown",
                ("asr", "delay"): "recogniser words, measured arrival",
                ("asr", "own"): "recogniser words, measured arrival, clock = its word start"}


def tables_set(name, sub=None):
    """results/.../tlm_on_real_stream.txt: HEA at the sweep row closest to each ERC target, rows = model x stream, columns = horizon.
    sub = "noloop": the same table from the re-swept tables of stage noloop -> tlm_on_real_stream_noloop.txt."""
    from src.common.metrics import matched_rows, read_table
    meta = json.load(open(f"{adir(name)}/meta.json"))
    src_dir, suffix = (f"{rdir(name)}/{sub}", f"_{sub}") if sub else (rdir(name), "")
    sms = stream_models()
    shown = [m for m in models() if m not in sms or glob.glob(f"{src_dir}/h*/epa_metrics_{tag_of(m, *sms[m])}_{name}_h*.json")]
    wm = max([6] + [len(m) for m in shown])   # a stream-trained model's row exists only once it has been trained and scored
    trained_on = {"asr": ["this recogniser's own stream of the train split (src/train/tlm.py --stages train_stream: same recipe,",
                          "# same train / dev dialogues, turns and labels as the cells; every word at its real arrival frame, clock = the recogniser's word start)."],
                  "timing": ["the DATASET words at this recogniser's arrival times, train split (same stage and recipe; clock = the arrival",
                             "# itself, nothing of the dataset's word times): the control that separates the real word timing from the recogniser's words."]}
    L = [f"# exp8: the existing T-LMs on a real streaming recogniser's word stream, NO retraining.  Set {name}.",
         *(["# ONLY the dialogues in which the recogniser never loops (align: no token longer than LOOP_FRAMES): the stored frame",
            "# probabilities of stage tlm re-swept on them (float16, so a cell can differ by 0.1 from a table of the model run)."] if sub else []),
         f"# Recogniser {asr_name()} ({run_note(meta)[1]}); a word arrives at the end of the frame",
         f"# in which it has arrived (ARRIVAL = {ARRIVAL!r}).  Models: the constant-delay T-LM cells and the mixed-delay model (scored with a {DMIX_CLOCK_MS} ms clock).",
         "# Rows: which words and which arrival times the model reads.  'measured arrival' = every word at the frame the recogniser",
         "# delivered it; unless 'real lateness shown', each word still LOOKS as stale as under the model's own constant delay.",
         "# Cells: HEA at the sweep row closest to the ERC target; '*' = that row is more than 2 points off the target.",
         "# 'words seen' = mean share of a turn's words delivered before the turn ends.",
         "# src/experiments/exp8_streaming_asr.py --stages tables",
         *restart_note(meta),
         *[x for m in shown if m in sms for x in (f"# {m}: the T-LM TRAINED on " + trained_on[sms[m][0]][0], trained_on[sms[m][0]][1])]]
    info = None
    for t in ERC_TARGETS:
        L += ["", f"## HEA at ERC ~ {t}", f"{'model':{wm}s} {'word stream':54s} | " + " | ".join(f"{h:6d}" for h in HORIZONS_MS) + " | words seen"]
        for m in shown:
            for stream, clock in model_streams(m):
                tag, cells, seen = tag_of(m, stream, clock), [], []
                for h in HORIZONS_MS:
                    p = f"{src_dir}/h{h}/epa_metrics_{tag}_{name}_h{h}.json"
                    if not os.path.exists(p):
                        cells.append("     -"); continue
                    j = json.load(open(p)); info = info or (j["dialogues"], j["turns_scored"])
                    r = matched_rows(read_table(p), (t,))[t]
                    cells.append(f"{r['HEA']:5.1f}{'*' if abs(r['ERC'] - t) > 2 else ' '}")
                    sp = f"{src_dir}/h{h}/summary_{tag}_{name}.json"
                    if os.path.exists(sp) and "words_delivered_frac" in json.load(open(sp)):
                        seen.append(json.load(open(sp))["words_delivered_frac"])
                L.append(f"{m:{wm}s} {_STREAM_LABEL[(stream, clock)]:54s} | " + " | ".join(cells) + " | " + (f"{100.0 * sum(seen) / len(seen):5.1f} %" if seen else "     -"))
            L.append("")
    if info:
        L.insert(1, f"# {info[0]} dialogues, {info[1]} user turns >= 1 s scored.")
    open(f"{rdir(name)}/tlm_on_real_stream{suffix}.txt", "w").write("\n".join(L).rstrip() + "\n")
    print("\n".join(L))


# ----------------------------------------------------------------------------- noloop
def noloop_set(name):
    """The table of stage tables on the dialogues WITHOUT a recogniser loop (align's list): every stored evaluation of stage tlm
    is re-swept on them (src.tlm.evaluate --reuse_probs: no model, the reference row on the same dialogues) ->
    results/.../noloop/h<H>/epa_metrics_* and tlm_on_real_stream_noloop.txt."""
    loops = {l["dialogue"] for l in json.load(open(f"{rdir(name)}/recogniser_vs_dataset.json"))["loops"]["list"]}
    keep = [k for k in load_set(name)[0] if k not in loops]
    ids_file = f"{adir(name)}/ids_noloop.txt"
    if not os.path.exists(ids_file) or open(ids_file).read().split() != keep:
        open(ids_file, "w").write("\n".join(keep) + "\n")
    print(f"noloop [{name}]: {len(keep)} dialogues without a loop, {len(loops)} left out")
    for h in HORIZONS_MS:
        os.makedirs(f"{rdir(name)}/noloop/h{h}", exist_ok=True)
        os.makedirs(f"{adir(name)}/tlm_noloop/h{h}", exist_ok=True)
        for m in models():
            for stream, clock in model_streams(m):
                out = f"{adir(name)}/tlm/h{h}/{m}_{stream}{clock or ''}"
                to = f"{adir(name)}/tlm_noloop/h{h}/{m}_{stream}{clock or ''}"
                tag = tag_of(m, stream, clock)
                if not os.path.exists(f"{out}/frame_probs.pt"):
                    print(f"noloop: {out}/frame_probs.pt missing (stage tlm writes it; from the cluster: pull {adir(name)}/tlm/), skipped")
                    continue
                done = f"{to}/epa_metrics_{tag}_h{h}.json"
                if not (REUSE_TLM and os.path.exists(done) and os.path.getmtime(done) > max(os.path.getmtime(f"{out}/frame_probs.pt"), os.path.getmtime(ids_file))):
                    run(f"{PY} -m src.tlm.evaluate --ckpt {ckpt_of(h, m)} --delay_ms {model_delay(m)} --data {set_data(name)} "
                        f"--processed {set_processed(name)} --horizon_ms {h} --ids {ids_file} --out {out} --reuse_probs --tables_to {to}"
                        + ("" if stream == "dataset" else f" --stream {adir(name)}/stream_{stream}.json --stream_clock {clock}"), log=f"{to}.resweep.log")
                for f in glob.glob(f"{to}/epa_metrics_{tag}_h{h}.*"):
                    shutil.copy(f, f"{rdir(name)}/noloop/h{h}/" + os.path.basename(f).replace(f"_h{h}", f"_{name}_h{h}"))
    tables_set(name, sub="noloop")


# ----------------------------------------------------------------------------- figure
_TRAINED_ROW = {"asr": ("recogniser words", " (trained on them)"), "timing": ("timing stream", " (trained on it)")}
# the stream a T-LM was trained on -> its name in the figure's txt ("timing stream" = the dataset words at measured arrivals)


def figure_draw(png, val, tv, t, spread=None, ylabel=None):
    """The figure of stages figure and seeds: HEA by horizon at ERC t, one line per entry of FIGURE_STREAMS for FIGURE_MODEL
    (val[(stream, clock, h)]) and one per stream-trained T-LM (tv[model][h]); the numbers at the last line of FIGURE_STREAMS = its
    difference to the first (the reference).  spread = (the same two mappings with (low, high) per point): vertical bars."""
    import matplotlib.pyplot as plt
    from src.common.plotting import BLUE, BLUE_LIGHT, GRAY_DARK, ORANGE, ORANGE_LIGHT, new_figure, style_axes
    look = {("dataset", None): (GRAY_DARK, "--", "s"), ("timing", "delay"): (BLUE_LIGHT, "-", "o"), ("timing", "own"): (BLUE_LIGHT, ":", "o"),
            ("asr", "delay"): (BLUE, "-", "o")}
    label = {("dataset", None): "dataset transcript", ("timing", "delay"): "dataset words, ASR timing",
             ("timing", "own"): "dataset words, ASR timing, own clock", ("asr", "delay"): "streaming ASR"}
    trained = {"asr": (ORANGE, "streaming ASR, model trained on it"), "timing": (ORANGE_LIGHT, "dataset words, ASR timing, model trained on it")}
    # the stream a model was trained on -> colour, legend
    fig, ax = new_figure(figsize=(6.4, 4.2))

    def bars(ys, lohi, color):
        ax.errorbar(HORIZONS_MS, ys, yerr=[[y - lo for y, (lo, _) in zip(ys, lohi)], [hi - y for y, (_, hi) in zip(ys, lohi)]],
                    fmt="none", ecolor=color, elinewidth=1.2, capsize=3)

    for stream, clock in FIGURE_STREAMS:
        c, ls, mk = look[(stream, clock)]
        ax.plot(HORIZONS_MS, [val[(stream, clock, h)] for h in HORIZONS_MS], color=c, ls=ls, marker=mk, lw=1.8, markersize=5,
                label=label[(stream, clock)])
        if spread:
            bars([val[(stream, clock, h)] for h in HORIZONS_MS], [spread[0][(stream, clock, h)] for h in HORIZONS_MS], c)
    for m, v in tv.items():
        ax.plot(HORIZONS_MS, [v[h] for h in HORIZONS_MS], color=trained[stream_models()[m][0]][0], ls="-", marker="D", lw=1.8, markersize=5,
                label=trained[stream_models()[m][0]][1])
        if spread:
            bars([v[h] for h in HORIZONS_MS], [spread[1][m][h] for h in HORIZONS_MS], trained[stream_models()[m][0]][0])
    (s0, c0), (s1, c1) = FIGURE_STREAMS[0], FIGURE_STREAMS[-1]
    for h in HORIZONS_MS:
        ax.annotate(f"{val[(s1, c1, h)] - val[(s0, c0, h)]:+.1f}", (h, min(val[(s1, c1, h)], val[(s0, c0, h)])),
                    textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9, color=look[(s1, c1)][0])
    low = [lo for lo, _ in spread[0].values()] + [lo for v in spread[1].values() for lo, _ in v.values()] if spread else []
    ax.set_ylim(min(list(val.values()) + [x for v in tv.values() for x in v.values()] + low) - 3, None)
    ax.set_xscale("log"); ax.set_xticks(HORIZONS_MS, [str(h) for h in HORIZONS_MS]); ax.minorticks_off()
    ax.set_xlabel("horizon (ms)"); ax.set_ylabel(ylabel or f"HEA (%) at ERC {t} %"); style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    # the title names no dialogue count and no subset (Hikmet, 14 Dec 2026): which dialogues a figure covers is said by its
    # file name (_noloop, _seeds) and by the first line of its txt
    ax.set_title("Text model: dataset transcript vs. streaming ASR", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(png, facecolor=fig.get_facecolor(), dpi=200); plt.close(fig)


def figure_set(name):
    """results/.../tlm_on_real_stream[_noloop].png + ..._figure.txt: HEA by horizon for FIGURE_MODEL at FIGURE_ERC, one line per
    entry of FIGURE_STREAMS; the numbers at the last line = its difference to the first (the reference).  HEA is read at EXACTLY
    the ERC target (hea_at_erc: linear between the two bracketing sweep rows), not at the closest row as in the tables: the lines
    differ by 1-4 points and the closest rows of two lines can sit 1 ERC to either side of the target.  The txt lists the plotted
    values and the same at the other ERC_TARGETS.  One figure per set of tables that exists (all dialogues; stage noloop's).
    Every stream-trained T-LM of STREAM_MODELS that has been scored is one more line (its stream read by the model trained on it).
    The seed-0 models only (the seeds: stage seeds)."""
    from src.common.metrics import hea_at_erc, read_table
    targets = sorted({FIGURE_ERC, *ERC_TARGETS}, reverse=True)
    for sub in (None, "noloop"):
        src_dir = f"{rdir(name)}/{sub}" if sub else rdir(name)
        val, info = {}, None
        for stream, clock in FIGURE_STREAMS:
            for h in HORIZONS_MS:
                p = f"{src_dir}/h{h}/epa_metrics_{tag_of(FIGURE_MODEL, stream, clock)}_{name}_h{h}.json"
                if os.path.exists(p):
                    j = json.load(open(p)); info = info or (j["dialogues"], j["turns_scored"])
                    for t in targets:
                        val[(stream, clock, h, t)] = hea_at_erc(read_table(p), t)
        if len(val) < len(FIGURE_STREAMS) * len(HORIZONS_MS) * len(targets):
            print(f"figure [{name}]: tables of {src_dir} incomplete, no figure"); continue
        tv = {}   # the stream-trained models' lines: a model only when all of its tables exist
        for m, (s, c) in stream_models().items():
            v = line_values(name, src_dir, m, s, c, targets)
            if v is not None:
                tv[m] = v
        who = f"{name}: {info[0]} dialogues" + (" without a recogniser loop" if sub else "") + f", {info[1]} user turns"
        L = [f"# exp8 figure: T-LM {FIGURE_MODEL} on the dataset transcript and on the live recogniser's stream, no retraining ({who}).",
             f"# HEA at exactly the ERC target (linear between the two bracketing sweep rows; the tables give the closest row).  The figure draws ERC {FIGURE_ERC}.",
             "# src/experiments/exp8_streaming_asr.py --stages figure", "",
             f"{'ERC':>4s}  {'word stream':52s} | " + " | ".join(f"{h:5d}" for h in HORIZONS_MS)]
        for t in targets:
            for stream, clock in FIGURE_STREAMS:
                L.append(f"{t:4d}  {_STREAM_LABEL[(stream, clock)]:52s} | " + " | ".join(f"{val[(stream, clock, h, t)]:5.1f}" for h in HORIZONS_MS))
            (s0, c0), (s1, c1) = FIGURE_STREAMS[0], FIGURE_STREAMS[-1]
            L.append(f"{t:4d}  {'  last line minus first':52s} | " + " | ".join(f"{val[(s1, c1, h, t)] - val[(s0, c0, h, t)]:+5.1f}" for h in HORIZONS_MS))
            for m, v in tv.items():
                s, (words, on) = stream_models()[m][0], _TRAINED_ROW[stream_models()[m][0]]
                L.append(f"{t:4d}  {words + ', T-LM ' + m + on:52s} | " + " | ".join(f"{v[(h, t)]:5.1f}" for h in HORIZONS_MS))
                if (s, "delay") in FIGURE_STREAMS:
                    L.append(f"{t:4d}  {'  that minus ' + FIGURE_MODEL + ' on the ' + words:52s} | " + " | ".join(f"{v[(h, t)] - val[(s, 'delay', h, t)]:+5.1f}" for h in HORIZONS_MS))
                L.append(f"{t:4d}  {'  that minus the first line':52s} | " + " | ".join(f"{v[(h, t)] - val[(s0, c0, h, t)]:+5.1f}" for h in HORIZONS_MS))
        L += ["", "# The other T-LMs of MODELS, read the same way (not drawn):"]
        for m in [m for m in MODELS if m != FIGURE_MODEL]:
            for t in targets:
                for stream, clock in FIGURE_STREAMS:
                    ps = [f"{src_dir}/h{h}/epa_metrics_{tag_of(m, stream, clock)}_{name}_h{h}.json" for h in HORIZONS_MS]
                    if all(os.path.exists(q) for q in ps):
                        L.append(f"{t:4d}  {m + '  ' + _STREAM_LABEL[(stream, clock)]:52s} | " + " | ".join(f"{hea_at_erc(read_table(q), t):5.1f}" for q in ps))
        out = f"{rdir(name)}/tlm_on_real_stream{'_' + sub if sub else ''}"
        t = FIGURE_ERC
        figure_draw(out + ".png", {(s, c, h): val[(s, c, h, t)] for s, c in FIGURE_STREAMS for h in HORIZONS_MS},
                    {m: {h: v[(h, t)] for h in HORIZONS_MS} for m, v in tv.items()}, t)
        open(out + "_figure.txt", "w").write("\n".join(L) + "\n")
        print("\n".join(L)); print("figure ->", out + ".png")


# ----------------------------------------------------------------------------- seeds
def line_values(name, src_dir, m, stream, clock, targets):
    """{(h, t): HEA at exactly ERC t} of one row (model m on a stream) from the sweep tables under src_dir, read as the figure
    reads them (hea_at_erc); None unless the table of every horizon exists."""
    from src.common.metrics import hea_at_erc, read_table
    ps = {h: f"{src_dir}/h{h}/epa_metrics_{tag_of(m, stream, clock)}_{name}_h{h}.json" for h in HORIZONS_MS}
    if not all(os.path.exists(q) for q in ps.values()):
        return None
    return {(h, t): hea_at_erc(read_table(ps[h]), t) for h in HORIZONS_MS for t in targets}


def seeds_set(name):
    """results/.../tlm_on_real_stream_seeds.{txt,png}: the rows of the figure's txt over the training seeds of SEEDS (seed 0 = the
    models of every other table; seed s = src/train/tlm.py --set SEED=s, scored by stage tlm into <set>/seed<s>/).  Per row and
    horizon: HEA at exactly the ERC target for each seed -> mean and sample sd.  A difference of two rows = the difference of
    their means, with the smallest and the largest difference over all pairs of one seed of each row (the seeds of two models
    are not paired: seed 1 of one has nothing in common with seed 1 of the other).  A row needs its tables for every seed; the
    models left out are named in the header.  The figure = the figure of stage figure with seed means, bars from the lowest to
    the highest seed.  All dialogues (the tables without the recogniser's loops exist for seed 0 only)."""
    from statistics import mean, stdev
    if len(SEEDS) < 2:
        print(f"seeds [{name}]: one seed ({SEEDS}), nothing to summarise"); return
    targets = sorted({FIGURE_ERC, *ERC_TARGETS}, reverse=True)
    sms = stream_models()
    fig_rows = [(FIGURE_MODEL, s, c) for s, c in FIGURE_STREAMS]
    others = [m for m in MODELS if m != FIGURE_MODEL]
    rows = fig_rows + [(m, *sms[m]) for m in sms] + [(m, s, c) for m in others for s, c in FIGURE_STREAMS]
    per = {r: [line_values(name, sdir(name, seed), *r, targets) for seed in SEEDS] for r in rows}   # row -> one {(h, t): HEA} per seed
    have = [r for r in rows if all(v is not None for v in per[r])]
    left = [m for m in dict.fromkeys(r[0] for r in rows) if not any(r[0] == m for r in have)]
    if any(r not in have for r in fig_rows):
        print(f"seeds [{name}]: {FIGURE_MODEL} is not scored for every seed of {SEEDS} (stage tlm with these SEEDS), no table"); return
    j = json.load(open(f"{rdir(name)}/h{HORIZONS_MS[0]}/epa_metrics_{tag_of(*fig_rows[0])}_{name}_h{HORIZONS_MS[0]}.json"))

    def text(r):
        return f"{r[0]}  {_STREAM_LABEL[(r[1], r[2])]}" if r[0] not in sms else f"{_TRAINED_ROW[r[1]][0]}, T-LM {r[0]}{_TRAINED_ROW[r[1]][1]}"

    cw = 19   # cell width: "+12.3 [+11.0,+13.5]"

    def cells(r, t):
        return " | ".join(f"{f'{mean(v[(h, t)] for v in per[r]):.1f} ({stdev(v[(h, t)] for v in per[r]):.1f})':>{cw}s}" for h in HORIZONS_MS)

    def diff(a, b, t):
        out = []
        for h in HORIZONS_MS:
            pairs = [x[(h, t)] - y[(h, t)] for x in per[a] for y in per[b]]
            out.append(f"{f'{mean(v[(h, t)] for v in per[a]) - mean(v[(h, t)] for v in per[b]):+.1f} [{min(pairs):+.1f},{max(pairs):+.1f}]':>{cw}s}")
        return " | ".join(out)

    trained = [r for r in have if r[0] in sms]
    w = max(len(x) for x in [text(r) for r in have] + [f"  {a[0]} minus {m} on the dataset transcript" for a in trained for m in others]) + 1
    n = len(SEEDS)
    L = [f"# exp8 seeds: the rows of tlm_on_real_stream_figure.txt over the training seeds {', '.join(map(str, SEEDS))} of the T-LMs ({name}: {j['dialogues']} dialogues, {j['turns_scored']} user turns).",
         "# A seed sets the initialisation of the new parameters, the order of the training examples and the dropout; the recipe, the training",
         "# data, the recogniser's streams and the test set are the same.  Seed 0 = the models of every other table; seed s = the replicates of",
         "# src/train/tlm.py --set SEED=<s>.  Cells: HEA at exactly the ERC target, mean over the seeds (sample sd).  A 'minus' line: the difference",
         f"# of the two means [smallest, largest difference over the {n * n} pairs of one seed of each row]: the seeds of two models are not paired.",
         *([f"# No row for {', '.join(left)}: not trained with every seed."] if left else []),
         "# src/experiments/exp8_streaming_asr.py --stages seeds   (after --stages tlm with the same SEEDS)", "",
         f"{'ERC':>4s}  {'word stream':{w}s} | " + " | ".join(f"{h:>{cw}d}" for h in HORIZONS_MS)]
    ref = fig_rows[0]
    for t in targets:
        for r in fig_rows:
            L.append(f"{t:4d}  {text(r):{w}s} | " + cells(r, t))
        L.append(f"{t:4d}  {'  last line minus first':{w}s} | " + diff(fig_rows[-1], ref, t))
        for r in trained:
            L.append(f"{t:4d}  {text(r):{w}s} | " + cells(r, t))
            if (FIGURE_MODEL, r[1], "delay") in fig_rows:
                L.append(f"{t:4d}  {'  that minus ' + FIGURE_MODEL + ' on the ' + _TRAINED_ROW[r[1]][0]:{w}s} | " + diff(r, (FIGURE_MODEL, r[1], "delay"), t))
            L.append(f"{t:4d}  {'  that minus the first line':{w}s} | " + diff(r, ref, t))
        for a in trained:
            for b in trained:
                if a[1] == "asr" and b[1] == "timing":   # the recogniser's words against the control with the dataset words
                    L.append(f"{t:4d}  {'  ' + a[0] + ' minus ' + b[0]:{w}s} | " + diff(a, b, t))
        for m in others:
            for r in [r for r in have if r[0] == m]:
                L.append(f"{t:4d}  {text(r):{w}s} | " + cells(r, t))
            if (m, *FIGURE_STREAMS[0]) in have:
                for a in trained:
                    L.append(f"{t:4d}  {'  ' + a[0] + ' minus ' + m + ' on the dataset transcript':{w}s} | " + diff(a, (m, *FIGURE_STREAMS[0]), t))
        L.append("")
    L += [f"# Per seed ({' / '.join(map(str, SEEDS))}):", f"{'ERC':>4s}  {'word stream':{w}s} | " + " | ".join(f"{h:>{cw}d}" for h in HORIZONS_MS)]
    for t in targets:
        for r in have:
            L.append(f"{t:4d}  {text(r):{w}s} | " + " | ".join(f"{' / '.join(f'{v[(h, t)]:.1f}' for v in per[r]):>{cw}s}" for h in HORIZONS_MS))
    t = FIGURE_ERC
    val = {(s, c, h): [v[(h, t)] for v in per[(FIGURE_MODEL, s, c)]] for s, c in FIGURE_STREAMS for h in HORIZONS_MS}
    tv = {r[0]: {h: [v[(h, t)] for v in per[r]] for h in HORIZONS_MS} for r in trained}
    out = f"{rdir(name)}/tlm_on_real_stream_seeds"
    figure_draw(out + ".png", {k: mean(x) for k, x in val.items()}, {m: {h: mean(x) for h, x in v.items()} for m, v in tv.items()}, t,
                spread=({k: (min(x), max(x)) for k, x in val.items()}, {m: {h: (min(x), max(x)) for h, x in v.items()} for m, v in tv.items()}),
                ylabel=f"HEA (%) at ERC {t} %, mean of {n} seeds")
    open(out + ".txt", "w").write("\n".join(L).rstrip() + "\n")
    print("\n".join(L)); print("seeds ->", out + ".png")


def main():
    stages, _ = settings(globals(), __doc__, presets=_PRESETS)
    for name, fn in (("transcribe", None), ("align", align_set), ("delays", delays_set), ("streams", streams_set), ("tlm", tlm_set), ("tables", tables_set),
                     ("noloop", noloop_set), ("figure", figure_set), ("seeds", seeds_set)):
        if not stage(name, stages):
            continue
        if fn is None:
            transcribe()
        else:
            for s in EVAL_SETS:
                fn(s)


if __name__ == "__main__":
    main()
