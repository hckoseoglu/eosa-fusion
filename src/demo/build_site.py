"""demo -- a static web page that shows four test turns at one horizon (h = 480 ms) with the report's models

WHAT      Four hand-picked user turns of the SpokenWOZ test set, each with its audio, what the models receive (user and
          system waveform, the words in the frame they reach the text model) and what every model outputs (one probability per
          frame, its threshold at 15 % wasted computation, the last 480 ms of the turn, the first fire and its outcome).
          Second iteration (20 Dec 2026, Hikmet: "too much text, figures too complex"): codec frames, clock tokens, the
          transcript-time row and the context line were dropped from the figure; clicking the figure plays from that point:
            audio_wins    the turn ends without a clear verbal ending: the audio model fires in time, the text model late
            text_wins     the user pauses mid-sentence: the audio model fires early, the text model waits for the end
            fusion_fixes  the two single models are wrong in different ways, early fusion fires in time
            asr_delay     one turn read by the text model without and with a 480 ms ASR delay
HOW       Stored per-frame test probabilities only (no model is run).  `check` re-scores every model with the repo's metric
          sweep (src/common/metrics.py) and compares HEA at ERC 15 with the report; the threshold of every model is the sweep
          row closest to ERC 15 (the row the report's tables read).  `candidates` scores every user turn >= 1 s of the 984
          test dialogues with the repo's per-turn metric (src/utils/fc_metrics.py) at those thresholds, ranks the turns per
          example type and writes the top CANDIDATES_N with their transcripts (plus one quick plot each under
          output/demo/candidates/ to look at); the turn shown per type is EXAMPLES[type]["turn"] (None = the top candidate).
          The text stream is built by the text model's own code (src.tlm.data.build_examples: a word arrives in the first
          frame that ends at or after its end time + the delay), the gold end of turn is the VAD-refined end (the audio
          pipeline's processed_test.json, the same frames as every metric).
REQUIRES  data/dump_full/spokenwoz/processed_test.json, data/SpokenWOZ/text_5700_test/data.full.json        (exp1, prepare_spokenwoz)
          the per-frame test probabilities in MODELS (exp7 ROUND='r2': the audio model fcall_bb3200, the text model of cell
          h480_d0 and the early-fusion run f3c_L6_e15_s<seed>; src/train/tlm.py: the text models h480/d0 and h480/d480)
          the test audio: data/SpokenWOZ*/audio_5700_test/<dialogue>.wav, else the Hugging Face copy of the test-audio zip
          (prepare_spokenwoz's download, read from the local cache); ffmpeg for the mp3 clips
MODELS    none (stored probabilities).
OUTPUTS   results/demo/sanity_check.txt         HEA at ERC 15 recomputed from the files the page uses vs the report, thresholds
          results/demo/thresholds.json          the threshold of every model (closest sweep row to ERC 15) and its row
          results/demo/selection.txt            per example type: the top candidates with transcripts and outcomes, the turn
                                                shown and why (EXAMPLES), the runners-up
          demo/site/                            the static site: index.html, style.css, app.js, data.js, clips/<type>.mp3
          output/demo/candidates/<type>_<rank>_<dialogue>_t<turn>.png   one plot per candidate (not part of the site)
RUN       python src/demo/build_site.py                                  (all stages, ~5 min on a laptop)
          python src/demo/build_site.py --stages clips,data,site         (after changing EXAMPLES)
          view: open demo/site/index.html, or  python -m http.server -d demo/site 8000  and browse http://localhost:8000
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.common.experiment import settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["check", "candidates", "clips", "data", "site"]
HORIZON_MS = 480  # the one horizon of the page
ERC_TARGET = 15  # wasted-computation budget (%) at which every model's threshold is set (the report's operating point)
COLLAR = 1  # frames: a first in-window fire within the window's first COLLAR + 1 frames is "on time" (HEA, the metric's collar)
MIN_TURN_S = 1.0  # the report's evaluation filter: user turns of at least 1 s are scored
TEST_IDS = "results/selected_984_dialogues.txt"  # the 984 test dialogues of the fusion experiments; candidates come from these
MODELS = {  # key -> what the page calls it, its stored test probabilities, the dialogues of the sweep behind the report's number,
    # the report's number (HEA at ERC 15) and how the report reads it ("closest" sweep row or "exact" = interpolated at ERC 15)
    "audio": dict(label="audio model", kind="dump", probs="output/audio_train/dump_fcall_bb3200_test1000_h480_slim", ids=TEST_IDS,
                  report=49.4, read="closest", source="main.tex Table 1 / figures/fusion.txt (audio, 480 ms)"),
    "text": dict(label="text model", kind="frame_probs", probs="output/tlm_r2/h480/d0/test1000/frame_probs.pt", ids=TEST_IDS,
                 report=51.6, read="closest", source="main.tex Table 1 / figures/fusion.txt (text, no ASR delay, 480 ms)"),
    "fusion": dict(label="early fusion", kind="frame_probs", probs="output/fusion_depth_r2/h480_d0/f3c_L6_e15_s0/test/frame_probs.pt",
                   ids=TEST_IDS, report=63.3, read="closest",
                   source="results/fusion_depth_r2/cells/h480_d0/run_f3c_L6_e15_s0.json (seed 0; Table 1 = mean of 3 seeds, 63.6)"),
    "text_d0": dict(label="text model, no delay", kind="frame_probs", probs="output/tlm/h480/d0/test1000/frame_probs.pt", ids=None,
                    report=52.6, read="exact", source="figures/single_models.txt (text, ASR delay 0 ms, 480 ms; 1000 dialogues)"),
    "text_d480": dict(label="text model, words 480 ms late", kind="frame_probs", probs="output/tlm/h480/d480/test1000/frame_probs.pt",
                      ids=None, report=48.0, read="exact", source="figures/single_models.txt (text, ASR delay 480 ms, 480 ms; 1000 dialogues)"),
}
DELAYS_MS = {"text": 0, "fusion": 0, "text_d0": 0, "text_d480": 480}  # ASR delay of every model that reads words (its input stream)
EXAMPLES = {  # one section per type, in page order.  turn = (dialogue, index of the turn in data.json's log); None = the top candidate.
    # models = the curves of the section; streams = the ASR delays of the text-input rows; title / sentence = the page text; why = the
    # reason for the choice (results/demo/selection.txt lists the runners-up)
    "audio_wins": dict(turn=("MUL0854", 24), models=["audio", "text", "fusion"], streams=[0],
                       title="Audio wins",
                       sentence="The caller ends with a short \u201cokay\u201d. The audio model hears it and fires on time; the word reaches "
                                "the text model only after the turn has ended, so the text model never fires.",
                       why="the 'short yes' case of the brief: the turn is a backchannel ('ya', over the system's speech) and 'okay'; the text "
                           "model stays near 0.06 for the whole turn, the audio model and early fusion cross in the window's first frames. "
                           "The other candidates end with complete requests, where the text model's silence is less telling. As in every "
                           "audio-wins turn of the pool, the last word ('okay') reaches the text model only after the end (its dataset "
                           "end time is 0.24 s after the VAD end)"),
    "text_wins": dict(turn=("MUL0686", 16), models=["audio", "text", "fusion"], streams=[0],
                      title="Text wins",
                      sentence="The caller pauses in the middle of the sentence. The audio model takes the pause for the end and fires 1.2 s "
                               "too early; the text model waits until the request is complete and fires on time.",
                      why="the only listed candidate where all three criteria hold and early fusion is also on time (no third behaviour to "
                          "explain); the audio model's early fire falls inside the 0.44 s pause; natural booking request. MUL1668 turn 10 "
                          "is an ASR fragment ('about the train i d'), MUL3492 turn 46 has early fusion early by 1.5 s"),
    "fusion_fixes": dict(turn=("MUL0115", 2), models=["audio", "text", "fusion"], streams=[0],
                         title="Early fusion wins",
                         sentence="The caller speaks slowly and hesitates. The audio model fires 2.1 s too early and the text model never "
                                  "fires; early fusion hears the voice and reads the words, and fires on time.",
                         why="audio early (in the slow, hesitant first half of the request), text silent, early fusion crosses at the first frame of the window "
                             "and climbs to 0.96; the clearest fusion curve of the list. SNG0009 turn 0 (a "
                             "greeting, text early) and MUL0132 turn 16 (a name) passed over; runner-up MUL0687 turn 16, whose fusion curve "
                             "only just crosses"),
    "asr_delay": dict(turn=("MUL1732", 20), models=["text_d0", "text_d480"], streams=[0, 480],
                      title="Late words",
                      sentence="The same turn read twice by the text model. Without delay it fires on time once \u201csix\u201d arrives. "
                               "With the words 480 ms late, \u201csix\u201d comes only in the last frame and the model fires 0.40 s late.",
                      why="the delay effect in one word: at 0 ms 'six' arrives at the window's first frame and the probability jumps over "
                          "the threshold; at 480 ms it arrives in the last frame of the turn and 'of them' never arrives. MUL1712 turn 4 (top "
                          "score) is an ASR fragment; runner-up MUL3292 turn 44 ('Yes, and it should be a four star'), same outcome, smaller jump"),
}
CANDIDATE_TURN_S = (2.0, 6.0)  # candidates: user turns of this length (s, VAD) only
CANDIDATES_N = 8  # candidates: listed per type
EARLY_MIN_S = 1.0  # text_wins: the audio model's first fire at least this long before the window
PAUSE_MIN_S = 0.3  # text_wins: a silence of at least this length inside the user's speech before the window
PAUSE_DB = 25.0  # text_wins: a 20 ms frame is silent when it is this many dB under the turn's speech level (95th percentile)
AVOID = (r"\b(number|numbers|postcode|post code|zip|phone|telephone|mobile|reference|email|e-mail|address|spell|spelled|"
         r"letter|letters|dot|com|at sign|plate|id|code|zero|oh|double|triple)\b|\d|\b[a-z] for [a-z]+")  # candidates: transcripts with these are left out
# (spelled or dictated names, numbers, addresses, booking references); and any run of 2+ one-letter words other than "a" / "i"
CLIP_PRE_S = 0.8  # clips: audio before the user's turn starts
CLIP_POST_S = 1.0  # clips: audio after the end of the turn
SYSTEM_GAP_S = 2.0  # clips: when the system's previous turn ended less than this before the user's turn, the clip starts ...
SYSTEM_TAIL_S = 1.2  # ... this long before the end of the system's turn
SYSTEM_GAIN = 0.45  # clips: the system channel is mixed in at this gain (the user channel at 1), then the mix is peak-normalised
MP3_KBPS = 48  # clips: mono mp3 at 16 kHz
WAVE_RATE = 100  # data: waveform envelope points per second
LATE_FRAMES = 25  # data: words arriving up to this many frames after the end of the turn are drawn after it, marked as too late
PROCESSED_TEST = "data/dump_full/spokenwoz/processed_test.json"
TEST_JSON = "data/SpokenWOZ/text_5700_test/data.full.json"
AUDIO_DIRS = ["data/SpokenWOZ_full/audio_5700_test", "data/SpokenWOZ/audio_5700_test"]  # local test wavs, searched in order
AUDIO_ZIP = ("ssz1111/SpokenWOZ-Test-Audio-Fixed", "audio_5700_test.zip")  # else the test-audio zip (Hugging Face cache)
TEMPLATE = "src/demo/site_template"
SITE_DIR = "demo/site"
OUT_DIR = "results/demo"
WORK_DIR = "output/demo"
# ==================================================================================

_FREQ = 12.5
_DT = 1.0 / _FREQ
_H = int(HORIZON_MS * _FREQ // 1000)  # frames in the window (recomputed in main after --set)


# ---------------------------------------------------------------------------------------------------- inputs
def ids_of(path):
    from src.common.paths import read_ids
    return read_ids(path)


def processed():
    if "_processed" not in _CACHE:
        _CACHE["_processed"] = json.load(open(PROCESSED_TEST))
    return _CACHE["_processed"]


def dialogues():
    if "_data" not in _CACHE:
        _CACHE["_data"] = json.load(open(TEST_JSON))
    return _CACHE["_data"]


_CACHE = {}


def aligned(keys):
    """{dialogue: aligned labels [T]} and {dialogue: T} on the pipeline's 80 ms grid (the labels every T-LM table uses)."""
    from src.tlm.evaluate import aligned_all
    return aligned_all(processed(), keys)


def load_model_probs(key, keys=None):
    """{dialogue: float32 [T]} of one model; keys None = every dialogue the file has (and processed_test.json knows)."""
    import numpy as np
    import torch
    m = MODELS[key]
    if m["kind"] == "dump":
        names = sorted(f[:-3] for f in os.listdir(m["probs"]) if f.endswith(".pt"))
        names = [k for k in names if keys is None or k in set(keys)]
        out = {}
        for k in names:
            a = torch.load(os.path.join(m["probs"], f"{k}.pt"), map_location="cpu", weights_only=False)
            out[k] = a["probs"][:, 0].float().numpy()
        return out
    stored = torch.load(m["probs"], map_location="cpu")
    names = [k for k in (keys if keys is not None else stored) if k in stored and k in processed()]
    return {k: stored[k].float().numpy().astype(np.float32) for k in names}


def all_thresholds():
    """The exact float32 thresholds of the sweep, in the order of its rows (src/common/metrics.THR)."""
    import torch
    from src.common.metrics import THR, _segments
    return torch.cat([torch.linspace(*s) for s in _segments(THR)])


# ---------------------------------------------------------------------------------------------------- check
def check():
    from src.common.metrics import hea_at_erc, sweep
    os.makedirs(OUT_DIR, exist_ok=True)
    thr_all = all_thresholds()
    lines = [f"# demo sanity check: HEA (%) at ERC {ERC_TARGET} at h = {HORIZON_MS} ms, recomputed with src/common/metrics.sweep from the",
             "# probability files the page uses, against the report's number.  'closest' = the sweep row whose ERC is closest to the",
             "# target (Table 1); 'exact' = linear between the two rows around it (Figure 4).  The page's threshold = the closest row.",
             "# python src/demo/build_site.py --stages check", "",
             f"{'model':14s} | {'dialogues':>9s} | {'turns':>6s} | {'closest row: thr   ERC   HEA':>29s} | {'exact':>5s} | {'report':>6s} ({'read':7s}) | diff | probabilities / report source"]
    thresholds = {}
    for key, m in MODELS.items():
        ids = ids_of(m["ids"]) if m["ids"] else None
        probs = load_model_probs(key, ids)
        al, L = aligned(list(probs))
        probs = {k: v[:L[k]] for k, v in probs.items()}
        n_dlg, n_turns, rows = sweep(probs, al, HORIZON_MS, _FREQ)
        i = min(range(len(rows)), key=lambda j: abs(rows[j]["ERC"] - ERC_TARGET))   # = matched_rows (first of equal distances)
        r = rows[i]
        exact = hea_at_erc(rows, ERC_TARGET)
        mine = r["HEA"] if m["read"] == "closest" else exact
        thresholds[key] = {"thr": float(thr_all[i]), "row": r, "hea_exact": round(exact, 1), "dialogues": n_dlg, "turns": n_turns,
                           "label": m["label"], "report": m["report"]}
        lines.append(f"{key:14s} | {n_dlg:9d} | {n_turns:6d} | {r['thr']:13.4f} {r['ERC']:5.1f} {r['HEA']:5.1f} | {exact:5.1f} | "
                     f"{m['report']:6.1f} ({m['read']:7s}) | {round(mine - m["report"], 1) + 0.0:+4.1f} | {m['probs']}  <-  {m['source']}")
        print(lines[-1], flush=True)
    open(f"{OUT_DIR}/sanity_check.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"horizon_ms": HORIZON_MS, "erc_target": ERC_TARGET, "models": thresholds}, open(f"{OUT_DIR}/thresholds.json", "w"), indent=2)
    print(f"-> {OUT_DIR}/sanity_check.txt, {OUT_DIR}/thresholds.json")


def thresholds():
    return json.load(open(f"{OUT_DIR}/thresholds.json"))["models"]


# ---------------------------------------------------------------------------------------------------- per-turn outcomes
def turn_outcomes(p, al, thr):
    """Per scored user turn of one dialogue, at one threshold, from the repo's per-turn metric (fc_metrics): {first frame of the
    turn: outcome}.  Frames are dialogue frames; a frame fires when p > thr (the metric's rule)."""
    import numpy as np
    import torch
    from src.common.metrics import USER_ID, make_cfg
    from src.utils.fc_metrics import evaluate_latency_parallel
    cfg = make_cfg(HORIZON_MS, _FREQ, (thr, thr, 1), MIN_TURN_S, COLLAR)
    x = torch.as_tensor(np.asarray(p, dtype=np.float32))[None, :, None]
    a = torch.as_tensor(np.asarray(al))
    out = {}
    for r in evaluate_latency_parallel(cfg, x, a, USER_ID, 0, None, a):
        s, e = int(r["turn_start"]), int(r["turn_end"])
        ws = e - _H + 1                                                   # first frame of the window
        fe, fi = int(r["first_non_interval"].reshape(-1)[0]), int(r["first_interval"].reshape(-1)[0])
        early = None if fe < 0 else s + fe
        inwin = None if fi < 0 else s + fi
        fc = float(r["interval_forecast"].reshape(-1)[0])
        out[s] = outcome(s, e, ws, early, inwin, hit=fc >= _H - COLLAR)
    return out


def outcome(s, e, ws, early, inwin, hit):
    o = {"start": s, "end": e, "window": ws, "early": early, "inwin": inwin, "hit": bool(hit)}
    if early is not None:
        o["kind"], o["by_s"] = "early", round((ws - early) * _DT, 2)
        o["label"] = f"{o['by_s']:.1f} s too early"
    elif inwin is None:
        o["kind"], o["label"] = "none", "never fires"
    elif hit:
        o["kind"], o["label"] = "on_time", "on time"
    else:
        o["kind"], o["by_s"] = "late", round((inwin - ws) * _DT, 2)
        o["label"] = f"{o['by_s']:.2f} s late"
    o["first"] = early if early is not None else inwin                  # the first fire of the turn (None = no fire)
    return o


# ---------------------------------------------------------------------------------------------------- audio
def wav(dialogue):
    """(samples [N, 2] float32: channel 0 = user, 1 = system; sample rate)."""
    import io
    import soundfile as sf
    for d in AUDIO_DIRS:
        p = f"{d}/{dialogue}.wav"
        if os.path.exists(p):
            y, sr = sf.read(p, dtype="float32", always_2d=True)
            return y, sr
    if "_zip" not in _CACHE:
        import zipfile
        from huggingface_hub import hf_hub_download
        try:      # the local cache first (no network); else prepare_spokenwoz's download
            path = hf_hub_download(AUDIO_ZIP[0], AUDIO_ZIP[1], repo_type="dataset", local_files_only=True)
        except Exception:
            path = hf_hub_download(AUDIO_ZIP[0], AUDIO_ZIP[1], repo_type="dataset")
        _CACHE["_zip"] = zipfile.ZipFile(path)
    y, sr = sf.read(io.BytesIO(_CACHE["_zip"].read(f"audio_5700_test/{dialogue}.wav")), dtype="float32", always_2d=True)
    return y, sr


def levels_db(x, sr, frame_s=0.02):
    import numpy as np
    n = int(sr * frame_s)
    m = len(x) // n
    if m == 0:
        return np.zeros(0)
    f = x[:m * n].reshape(m, n)
    return 10 * np.log10((f ** 2).mean(1) + 1e-10)


def longest_pause(y_user, sr, a_s, b_s):
    """The longest silence inside the user's speech in [a_s, b_s] (20 ms frames PAUSE_DB under the 95th percentile of the turn's
    level, between the first and the last speech frame) -> (length s, start s); also the turn's speech-to-noise level (dB)."""
    import numpy as np
    lv = levels_db(y_user[int(a_s * sr):int(b_s * sr)], sr)
    if len(lv) < 5:
        return 0.0, None, 0.0
    ref = np.percentile(lv, 95)
    speech = lv >= ref - PAUSE_DB
    idx = np.nonzero(speech)[0]
    best, best_at, run, run_at = 0, None, 0, None
    for i in range(idx[0], idx[-1] + 1):
        if not speech[i]:
            if run == 0:
                run_at = i
            run += 1
            if run > best:
                best, best_at = run, run_at
        else:
            run = 0
    snr = float(ref - np.percentile(lv, 10))
    return best * 0.02, (a_s + best_at * 0.02 if best_at is not None else None), snr


# ---------------------------------------------------------------------------------------------------- candidates
def avoid(words):
    text = " ".join(words)
    if re.search(AVOID, text):
        return True
    run = 0
    for w in words:
        run = run + 1 if (len(w) == 1 and w not in ("a", "i")) else 0
        if run >= 2:
            return True
    return False


def turn_text(t):
    s = t["text"]
    s = re.sub(r"\s+([,.?!])", r"\1", s)
    return s[:1].upper() + s[1:]


def candidates():
    """Score every user turn of the 984 test dialogues for every example type, list the top CANDIDATES_N per type."""
    from src.tlm.data import build_examples, vad_from_processed
    thr = thresholds()
    keys = ids_of(TEST_IDS)
    al, L = aligned(keys)
    data = dialogues()
    vad, _ = vad_from_processed(processed(), data, keys)
    ex = {(e.dialogue, e.events[0][3]): e for e in build_examples(data, vad, 0, ids=keys, h_frames=_H)}   # (dialogue, first frame) -> turn
    probs = {m: load_model_probs(m, keys) for m in MODELS}
    rows = []
    for k in keys:
        oc = {m: turn_outcomes(probs[m][k][:L[k]], al[k], thr[m]["thr"]) for m in MODELS if k in probs[m]}
        if len(oc) < len(MODELS):
            continue
        for s, o in oc["audio"].items():
            e = ex.get((k, s))
            if e is None:
                continue
            dur = (o["end"] - s + 1) * _DT
            words = [w["Word"].strip().lower() for w in data[k]["log"][e.turn_idx]["words"] if w["Word"].strip()]
            rows.append({"dialogue": k, "turn": e.turn_idx, "start": s, "end": o["end"], "dur": round(dur, 2), "n_words": len(words),
                         "text": turn_text(data[k]["log"][e.turn_idx]), "avoid": avoid(words),
                         "o": {m: oc[m][s] for m in MODELS}})
    pool = [r for r in rows if CANDIDATE_TURN_S[0] <= r["dur"] <= CANDIDATE_TURN_S[1] and not r["avoid"]]
    print(f"candidates: {len(rows)} scored turns, {len(pool)} of {CANDIDATE_TURN_S[0]}-{CANDIDATE_TURN_S[1]} s without names / numbers")

    def clean(o):      # one fire only, in the window: no wasted computation
        return o["kind"] in ("on_time", "late") and o["early"] is None

    def late_s(o):
        return 0.0 if o["kind"] == "on_time" else (o["by_s"] if o["kind"] == "late" else (_H * _DT if o["kind"] == "none" else -1))

    lists = {}
    # 1. audio in time, text late or silent, no early fire from either
    c = [dict(r, score=late_s(r["o"]["text"]) + 0.3 * (r["o"]["fusion"]["kind"] == "on_time"))
         for r in pool if r["o"]["audio"]["kind"] == "on_time" and clean(r["o"]["audio"])
         and r["o"]["text"]["kind"] in ("late", "none") and r["o"]["text"]["early"] is None]
    lists["audio_wins"] = c
    # 2. audio early by >= EARLY_MIN_S, text in time with no early fire, a pause in the speech where the audio model fires
    c2 = []
    for r in pool:
        a, t = r["o"]["audio"], r["o"]["text"]
        if not (a["kind"] == "early" and a["by_s"] >= EARLY_MIN_S and t["kind"] == "on_time" and clean(t)):
            continue
        c2.append(r)
    for r in c2:
        y, sr = wav(r["dialogue"])
        pause, at, snr = longest_pause(y[:, 0], sr, r["start"] * _DT, r["o"]["audio"]["window"] * _DT)
        r["pause_s"], r["pause_at"], r["snr_db"] = round(pause, 2), at, round(snr, 1)
        fire_s = r["o"]["audio"]["early"] * _DT
        r["fire_in_pause"] = at is not None and at - 0.2 <= fire_s <= at + pause + 0.6
        r["score"] = pause + 0.5 * r["fire_in_pause"] + 0.3 * (r["o"]["fusion"]["kind"] == "on_time" and r["o"]["fusion"]["early"] is None)
    lists["text_wins"] = [r for r in c2 if r["pause_s"] >= PAUSE_MIN_S]
    # 3. early fusion in time with no early fire, audio and text wrong in opposite directions
    c3 = []
    for r in pool:
        a, t, f = r["o"]["audio"], r["o"]["text"], r["o"]["fusion"]
        if not (f["kind"] == "on_time" and clean(f)):
            continue
        if a["kind"] == "early" and t["kind"] in ("late", "none") and t["early"] is None:
            c3.append(dict(r, score=min(a["by_s"], 2.0) + late_s(t)))
        elif t["kind"] == "early" and a["kind"] in ("late", "none") and a["early"] is None:
            c3.append(dict(r, score=min(t["by_s"], 2.0) + late_s(a)))
    lists["fusion_fixes"] = c3
    # 4. the text model without delay in time, with 480 ms delay late or silent; no early fire from either
    lists["asr_delay"] = [dict(r, score=(r["o"]["text_d480"]["by_s"] if r["o"]["text_d480"]["kind"] == "late" else 0.1))   # late before silent
                          for r in pool if r["o"]["text_d0"]["kind"] == "on_time" and clean(r["o"]["text_d0"])
                          and r["o"]["text_d480"]["kind"] in ("late", "none") and r["o"]["text_d480"]["early"] is None]
    for typ in lists:      # speech level for the ranking (clear speech first among equal scores) on the top of each list
        lst = sorted(lists[typ], key=lambda r: -r["score"])[:4 * CANDIDATES_N]
        for r in lst:
            if "snr_db" not in r:
                y, sr = wav(r["dialogue"])
                r["snr_db"] = round(longest_pause(y[:, 0], sr, r["start"] * _DT, (r["end"] + 1) * _DT)[2], 1)
        lists[typ] = sorted(lst, key=lambda r: (-round(r["score"], 1), -r["snr_db"]))[:CANDIDATES_N]
    os.makedirs(WORK_DIR, exist_ok=True)
    json.dump(lists, open(f"{WORK_DIR}/candidates.json", "w"), indent=1)
    write_selection(lists)
    plot_candidates(lists, probs, al)


def chosen(typ, lists=None):
    """(dialogue, turn) shown for a type: EXAMPLES[typ]['turn'] or the top candidate."""
    t = EXAMPLES[typ]["turn"]
    if t is not None:
        return tuple(t)
    lists = lists or json.load(open(f"{WORK_DIR}/candidates.json"))
    r = lists[typ][0]
    return r["dialogue"], r["turn"]


def write_selection(lists):
    thr = thresholds()
    out = [f"# demo: candidate turns per example type at h = {HORIZON_MS} ms, thresholds at ERC {ERC_TARGET} "
           f"({', '.join(f'{m} {thr[m]['thr']:.4f}' for m in MODELS)}).",
           f"# Pool: user turns of {CANDIDATE_TURN_S[0]}-{CANDIDATE_TURN_S[1]} s in the 984 test dialogues without names / numbers / spelling (AVOID).",
           "# Outcome of a model = its first fire: X s too early (before the window), on time (first two frames of the window), X s late",
           "# (later in the window), never fires.  To show another turn: EXAMPLES[<type>]['turn'] = (dialogue, turn) in src/demo/build_site.py.",
           "# python src/demo/build_site.py --stages candidates", ""]
    for typ, lst in lists.items():
        sel = chosen(typ, lists)
        out.append(f"## {typ}: {len(lst)} listed; shown: {sel[0]} turn {sel[1]}" + (" (top candidate)" if EXAMPLES[typ]["turn"] is None else ""))
        if EXAMPLES[typ].get("why"):
            out.append("why: " + EXAMPLES[typ]["why"])
        for i, r in enumerate(lst):
            extra = f" pause {r['pause_s']:.2f} s{' (audio fires in it)' if r.get('fire_in_pause') else ''}" if "pause_s" in r else ""
            mark = "  <- shown" if (r["dialogue"], r["turn"]) == sel else ""
            out.append(f"{i + 1}. {r['dialogue']} turn {r['turn']:2d}  {r['dur']:.2f} s  {r['n_words']:2d} words  level {r.get('snr_db', 0):4.1f} dB"
                       f"  score {r['score']:.2f}{extra}{mark}")
            out.append("   " + " | ".join(f"{m}: {r['o'][m]['label']}" for m in MODELS))
            out.append(f"   \"{r['text']}\"")
        out.append("")
    open(f"{OUT_DIR}/selection.txt", "w").write("\n".join(out) + "\n")
    print(f"-> {OUT_DIR}/selection.txt")


def plot_candidates(lists, probs, al):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    thr = thresholds()
    d = f"{WORK_DIR}/candidates"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    col = {"audio": "#eb6834", "text": "#2a78d6", "fusion": "#1baf7a", "text_d0": "#2a78d6", "text_d480": "#86b6ef"}
    for typ, lst in lists.items():
        ms = EXAMPLES[typ]["models"]
        for i, r in enumerate(lst):
            k, s, e = r["dialogue"], r["start"], r["end"]
            a, b = max(0, s - 10), e + 13
            y, sr = wav(k)
            fig, ax = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
            t = np.arange(int(a * _DT * sr), int(b * _DT * sr)) / sr
            ax[0].plot(t, y[int(a * _DT * sr):int(b * _DT * sr), 1], color="#bbb", lw=0.4)
            ax[0].plot(t, y[int(a * _DT * sr):int(b * _DT * sr), 0], color="#333", lw=0.4)
            fr = np.arange(a, b)
            for m in ms:
                ax[1].step((fr + 1) * _DT, probs[m][k][a:b], where="pre", color=col[m], lw=1.5, label=f"{m}: {r['o'][m]['label']}")
                ax[1].axhline(thr[m]["thr"], color=col[m], ls="--", lw=0.8)
            ws = e - _H + 1
            for x in ax:
                x.axvspan(ws * _DT, (e + 1) * _DT, color="#ddd", zorder=0)
                x.axvline((e + 1) * _DT, color="k", lw=0.8)
                x.axvline(s * _DT, color="k", lw=0.5, ls=":")
            ax[1].set_ylim(0, 1)
            ax[1].legend(fontsize=7, loc="upper left")
            ax[0].set_title(f"{typ} #{i + 1}: {k} turn {r['turn']}  \"{r['text'][:110]}\"", fontsize=7)
            fig.tight_layout()
            fig.savefig(f"{d}/{typ}_{i + 1}_{k}_t{r['turn']}.png", dpi=90)
            plt.close(fig)
    print(f"-> {d}/")


# ---------------------------------------------------------------------------------------------------- clips + data
def turn_frames(dialogue, turn_idx):
    """(first frame, last frame) of a user turn on the metric's grid, from the text model's own turn construction."""
    from src.tlm.data import build_examples, vad_from_processed
    data = dialogues()
    vad, _ = vad_from_processed(processed(), data, [dialogue])
    e = [x for x in build_examples(data, vad, 0, ids=[dialogue], h_frames=_H) if x.turn_idx == turn_idx]
    assert e, f"{dialogue} turn {turn_idx}: not a scored user turn"
    return e[0].events[0][3], e[0].events[-1][3]


def clip_bounds(dialogue, s, e):
    """Clip start / end (s), on frame boundaries: CLIP_PRE_S before the turn (or into the end of the system's turn just before
    it) to CLIP_POST_S after the end of the turn."""
    t0, t1 = s * _DT, (e + 1) * _DT
    c0 = t0 - CLIP_PRE_S
    sys_ends = [g["end_time"] for g in processed()[dialogue]["ch1"]["segments"] if g["turn"] == "system" and g["end_time"] <= t0 + 0.5]
    if sys_ends and t0 - max(sys_ends) < SYSTEM_GAP_S:
        c0 = min(c0, max(sys_ends) - SYSTEM_TAIL_S)
    c0 = max(0.0, math.floor(c0 / _DT) * _DT)
    c1 = math.ceil((t1 + CLIP_POST_S) / _DT) * _DT
    return round(c0, 2), round(c1, 2)


def clips():
    import numpy as np
    import soundfile as sf
    os.makedirs(f"{SITE_DIR}/clips", exist_ok=True)
    os.makedirs(WORK_DIR, exist_ok=True)
    for typ in EXAMPLES:
        k, ti = chosen(typ)
        s, e = turn_frames(k, ti)
        c0, c1 = clip_bounds(k, s, e)
        y, sr = wav(k)
        seg = y[int(round(c0 * sr)):int(round(c1 * sr))]
        mono = seg[:, 0] + SYSTEM_GAIN * seg[:, 1]
        mono = 0.89 * mono / max(1e-6, float(np.abs(mono).max()))          # peak at -1 dBFS
        tmp = f"{WORK_DIR}/{typ}.wav"
        sf.write(tmp, mono, sr)
        out = f"{SITE_DIR}/clips/{typ}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-ac", "1", "-ar", "16000", "-b:a", f"{MP3_KBPS}k", out], check=True)
        os.remove(tmp)
        print(f"{typ}: {k} turn {ti} clip {c0:.2f}-{c1:.2f} s -> {out} ({os.path.getsize(out) // 1024} KB)")


def envelope(x, sr):
    import numpy as np
    n = int(sr / WAVE_RATE)
    m = len(x) // n
    f = np.abs(x[:m * n].reshape(m, n)).max(1)
    return [round(float(v), 3) for v in f]


def stream_rows(dialogue, turn_idx, delay, f0, f1):
    """The text model's input for the turn at one ASR delay (src.tlm.data.build_examples): per frame a word (or several) or a
    clock token, with the time since the newest word received (the staleness input, 80 ms buckets; None before the first word)."""
    from src.tlm.data import B_MAX, B_NONE, _words_with_ends, build_examples, build_turn_events, vad_from_processed
    data = dialogues()
    vad, _ = vad_from_processed(processed(), data, [dialogue])
    e = [x for x in build_examples(data, vad, delay, ids=[dialogue], h_frames=_H) if x.turn_idx == turn_idx][0]
    ev = []
    for kind, w, b, t, y in e.events:
        ev.append({"f": t - f0, "kind": kind, "w": w, "stale": None if b == B_NONE else min(b, B_MAX)})
    # the words that arrive after the turn is over (the model never sees them): the same arrival rule on an open-ended turn
    late, _ = build_turn_events(_words_with_ends(data[dialogue]["log"][turn_idx]), f0, f1 + LATE_FRAMES, delay, h_frames=_H)
    after = [{"f": t - f0, "w": w} for kind, w, b, t, y in late if kind == "word" and t > f1]
    return {"delay_ms": delay, "events": ev, "after": after, "n_seen": e.n_words_seen, "n_total": e.n_words_total}


def site_data():
    thr = thresholds()
    data = dialogues()
    out = {"horizon_ms": HORIZON_MS, "erc_target": ERC_TARGET, "frame_s": _DT, "collar": COLLAR,
           "models": {m: {"label": MODELS[m]["label"], "thr": thr[m]["thr"],   # hea = the accuracy as the report reads it
                          "hea": thr[m]["row"]["HEA"] if MODELS[m]["read"] == "closest" else thr[m]["hea_exact"],
                          "erc": thr[m]["row"]["ERC"]} for m in MODELS},
           "examples": []}
    for typ, spec in EXAMPLES.items():
        k, ti = chosen(typ)
        s, e = turn_frames(k, ti)
        c0, c1 = clip_bounds(k, s, e)
        f0, f1 = int(round(c0 / _DT)), int(round(c1 / _DT))                     # clip frames [f0, f1)
        al, L = aligned([k])
        y, sr = wav(k)
        seg = y[int(round(c0 * sr)):int(round(c1 * sr))]
        turn = data[k]["log"][ti]
        ex = {"type": typ, "title": spec["title"], "sentence": spec["sentence"], "dialogue": k, "turn": ti,
              "clip": f"clips/{typ}.mp3", "clip_start_s": c0, "clip_len_s": round(c1 - c0, 2), "n_frames": f1 - f0,
              "turn_frames": [s - f0, e - f0], "window_first": e - _H + 1 - f0, "end_s": round((e + 1) * _DT - c0, 3),
              "vad_end_s": round([g["end_time"] for g in processed()[k]["ch0"]["segments"] if g["turn"] == "user"
                                  and abs(g["end_time"] - (e + 1) * _DT) < 0.2][0] - c0, 3),
              "transcript": turn_text(turn),
              "wave": {"rate": WAVE_RATE, "user": envelope(seg[:, 0], sr), "system": envelope(seg[:, 1], sr)},
              "streams": [stream_rows(k, ti, d, s, e) for d in spec["streams"]], "stream_first_frame": s - f0,
              "curves": {}}
        for m in spec["models"]:
            p = load_model_probs(m, [k])[k][:L[k]]
            o = turn_outcomes(p, al[k], thr[m]["thr"])[s]
            shift = {kk: (v - f0 if isinstance(v, int) else v) for kk, v in o.items() if kk in ("start", "end", "window", "early", "inwin", "first")}
            ex["curves"][m] = {"p": [round(float(v), 4) for v in p[f0:f1]], "outcome": {**o, **shift}, "delay_ms": DELAYS_MS.get(m)}
        out["examples"].append(ex)
        print(f"{typ}: {k} turn {ti} " + " | ".join(f"{m}: {ex['curves'][m]['outcome']['label']}" for m in spec["models"]))
    os.makedirs(SITE_DIR, exist_ok=True)
    with open(f"{SITE_DIR}/data.js", "w") as f:
        f.write("// written by src/demo/build_site.py (stage data); do not edit\nwindow.DEMO = ")
        json.dump(out, f, separators=(",", ":"))
        f.write(";\n")
    print(f"-> {SITE_DIR}/data.js ({os.path.getsize(f'{SITE_DIR}/data.js') // 1024} KB)")


def site():
    for name in os.listdir(TEMPLATE):
        shutil.copy(f"{TEMPLATE}/{name}", f"{SITE_DIR}/{name}")
    print(f"-> {SITE_DIR}/ ({', '.join(sorted(os.listdir(SITE_DIR)))})")


def main():
    global _H
    stages, _ = settings(globals(), __doc__)
    _H = int(HORIZON_MS * _FREQ // 1000)
    if stage("check", stages):
        check()
    if stage("candidates", stages):
        candidates()
    if stage("clips", stages):
        clips()
    if stage("data", stages):
        site_data()
    if stage("site", stages):
        site()


if __name__ == "__main__":
    main()
