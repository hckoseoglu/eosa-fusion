"""Decision-time token streams for the timing-aware text model (T-LM).  See ../timing_lm_plan.md.

One example = one user turn.  Context = previous `context_turns` turns, words only, role tokens.  The
current turn is a stream in ARRIVAL order on the 80 ms frame grid (frame t covers [t*DT, (t+1)*DT), the
decision for frame t is made at its end):
  * a word whose ASR end time is e_w is delivered at the first frame whose end >= e_w + delay; its
    sub-tokens carry the staleness bucket of (frame end - e_w)   (= its own lateness)
  * a frame in which no word is delivered emits one <tick> carrying (frame end - e_newest), where
    e_newest is the end time of the newest word delivered so far (bucket NONE before the first word)
  * context tokens and role tokens carry bucket NA
  * a MEASURED stream (a real recogniser, `stream=` of build_examples) gives every word its own arrival time instead of
    e_w + delay: the word is delivered at the first frame whose end >= its arrival, and its clock time (the e_w of the
    staleness buckets) is either the stream's own word time or (arrival - delay), see build_examples
Staleness bucket = min(floor(s / 80 ms), 40); 41 = NONE, 42 = NA.
Label at every tick and at the last sub-token of every word: 1 iff the frame is one of the last 12
frames of the turn on the acoustic (VAD) clock -- the audio pipeline's Eq. 2 label.  The turn's frames are
taken from the pipeline's own align_labels_with_frames over the rebuilt user-channel segment list
(frame_runs_from_bounds), so train and test use exactly the audio run's frame assignment; words delivered
after the last frame are never seen (they arrive after the turn is over).

Inputs are RAW ASR times (no time map); the turn bounds come from a VAD json (tlm.vad_turns) or,
for the test set, from the audio pipeline's processed_<mode>.json user segments.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field

import torch
from torch.utils.data import Dataset


FREQ = 12.5
DT = 1.0 / FREQ
H_FRAMES = 12
TICK = "<tick>"
B_MAX = 40            # buckets 0..40 = 0 ms .. 3.2 s+, 80 ms each
B_NONE = 41
B_NA = 42
N_BUCKETS = 43
EPS = 1e-6


def bucket(stale_s: float) -> int:
    return min(max(int(math.floor(stale_s / DT + EPS)), 0), B_MAX)


def frame_end(t: int) -> float:
    return (t + 1) * DT


ROLE_SYS = "<sys>"
ROLE_USR = "<usr>"


# --------------------------------------------------------------------------- raw SpokenWOZ json
def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def read_id_list(path: str) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def split_train_val(train_dev: dict, val_ids: list[str]) -> tuple[dict, dict]:
    val = set(val_ids)
    return ({k: v for k, v in train_dev.items() if k not in val},
            {k: v for k, v in train_dev.items() if k in val})


def turn_words(turn: dict) -> list[str]:
    """Lowercased words from the `words` list (punctuation is not in it)."""
    return [w["Word"].strip().lower() for w in turn["words"] if w["Word"].strip()]


_MAPPING = {"<system_end>": 0, "<user_end>": 1, "system": 2, "user": 3}


def frame_runs_from_bounds(bounds: list[tuple[float, float]]) -> list[tuple[int, int]]:
    """Exactly the audio pipeline's frame assignment: rebuild the user-channel segment list (fillers between
    user turns, from 0 to the last user end) and run its align_labels_with_frames; the i-th run of user frames
    is the i-th turn.  -> [(first_frame, last_frame)] (last_frame = -1 if a turn got no frame)."""
    from src.utils.data_utils import align_labels_with_frames
    labels, prev = [], 0.0
    for vs, ve in bounds:
        if vs > prev:
            labels.append(["<system_end>", prev, vs, ""])
        labels.append(["user", vs, ve, ""]); prev = ve
    if not labels:
        return []
    T = int(round((labels[-1][2] - labels[0][1]) * FREQ))
    al, _ = align_labels_with_frames(labels, T, _MAPPING)
    runs, t, n = [], 0, len(al)
    while t < n:
        if al[t] == 3:
            j = t
            while j + 1 < n and al[j + 1] == 3:
                j += 1
            runs.append((t, j)); t = j + 1
        else:
            t += 1
    # touching user turns (no filler) merge into one run of 3s: split them by their rounded boundary
    out, ri = [], 0
    i = 0
    while i < len(bounds):
        group = [i]
        while i + 1 < len(bounds) and bounds[i + 1][0] <= bounds[i][1]:
            i += 1; group.append(i)
        if ri >= len(runs):
            out.extend([(0, -1)] * len(group)); i += 1; continue
        r0, r1 = runs[ri]; ri += 1
        if len(group) == 1:
            out.append((r0, r1))
        else:
            cuts = [r0] + [min(r1 + 1, max(r0, int(round(bounds[g][0] * FREQ)))) for g in group[1:]] + [r1 + 1]
            out.extend([(cuts[g], cuts[g + 1] - 1) for g in range(len(group))])
        i += 1
    return out


@dataclass
class TimingExample:
    dialogue: str
    turn_idx: int
    context: list[tuple[str, list[str]]]            # [(role, words), ...] oldest first
    events: list[tuple]                             # (kind, word|None, bucket, frame, label)
    vad_start_s: float
    vad_end_s: float
    delay_ms: int
    n_words_seen: int
    n_words_total: int
    extra: dict = field(default_factory=dict)


def build_turn_events(words: list[tuple[str, int]], f0: int, fL: int, delay_ms: int,
                      h_frames: int = H_FRAMES, no_words: bool = False) -> tuple[list[tuple], int]:
    """words: [(word, end_ms)] in order, or [(word, clock_ms, arrival_ms)] for a measured stream (the word arrives at
    arrival_ms instead of end_ms + delay_ms; clock_ms is the time its staleness counts from); f0..fL: the turn's frames
    (from frame_runs_from_bounds).
    no_words: drop every word event (the turn becomes ticks only, bucket NONE) -- the prior-only ablation.
    -> (events, n_words_delivered)"""
    d = delay_ms / 1000.0
    if no_words:
        words = []
    if fL < f0:
        return [], 0
    first_pos = fL - h_frames + 1                     # frames >= first_pos are positive
    # delivery frame per word
    deliveries: dict[int, list[tuple[str, float]]] = {}
    n_seen = 0
    for item in words:
        w, e = item[0], item[1] / 1000.0
        a = (e + d) if len(item) < 3 else item[2] / 1000.0    # arrival: constant delay after the word end, or measured
        t = max(f0, int(math.ceil(a / DT - EPS)) - 1)         # first frame whose end >= the arrival
        if t > fL:
            continue                                   # arrives after the turn is over
        deliveries.setdefault(t, []).append((w, e)); n_seen += 1
    events = []
    e_newest = None
    for t in range(f0, fL + 1):
        fe = frame_end(t); y = 1 if t >= first_pos else 0
        if t in deliveries:
            for w, e in deliveries[t]:
                events.append(("word", w, bucket(fe - e), t, y))
                e_newest = e if e_newest is None else max(e_newest, e)
        else:
            b = B_NONE if e_newest is None else bucket(fe - e_newest)
            events.append(("tick", None, b, t, y))
    return events, n_seen


def _words_with_ends(turn: dict) -> list[tuple[str, int]]:
    return [(w["Word"].strip().lower(), int(w["EndTime"])) for w in turn["words"] if w["Word"].strip()]


def build_examples(dialogues: dict, vad: dict, delay_ms: int, context_turns: int = 6,
                   min_turn_s: float | None = None, ids: list[str] | None = None,
                   no_words: bool = False, h_frames: int = H_FRAMES,
                   delay_choices: list[int] | None = None, seed: int = 0,
                   stream: dict | None = None, stream_clock: str = "own") -> list[TimingExample]:
    """vad: {dialogue: [{"turn_idx", "vad_start_s", "vad_end_s", "dropped"}, ...]} (src.tlm.vad_turns format).
    `min_turn_s`: drop turns whose ACOUSTIC duration is shorter (EPA masks the loss for turns < 2 s).
    `h_frames`: the label window (the last h_frames frames of the turn are positive) = horizon_ms / 80.
    `delay_choices`: the mixed-delay model — every turn gets ONE constant delay drawn uniformly from this list
    (deterministic in `seed` and the turn order) instead of `delay_ms`; the example records the delay it got.
    `stream`: a measured word stream (src/experiments/exp8_streaming_asr.py, load_stream): {"streams": {dialogue:
    {turn_idx: [[word, own_time_ms, arrival_ms], ...]}}, "context": {dialogue: {turn_idx: [word, ...]}} (optional)}.  The
    turns, their frames and their labels stay the dataset's; only the words of the current turn (and, with "context", the
    words of earlier USER turns in the context) are replaced.  `stream_clock`: "own" = staleness counts from own_time_ms
    (the dataset word end, or the recogniser's word start); "delay" = from (arrival_ms - delay_ms), i.e. every word arrives
    exactly as stale as under a constant delay of delay_ms and only its arrival frame is real."""
    import random

    rng = random.Random(seed) if delay_choices else None
    keys = ids if ids is not None else list(dialogues)
    out: list[TimingExample] = []
    for k in keys:
        if k not in dialogues or k not in vad:
            continue
        log = dialogues[k]["log"]
        kept = sorted((v for v in vad[k] if not v.get("dropped")), key=lambda v: v["turn_idx"])
        runs = frame_runs_from_bounds([(v["vad_start_s"], v["vad_end_s"]) for v in kept])
        bounds = {v["turn_idx"]: (v, r) for v, r in zip(kept, runs)}
        turns = [("usr" if t["tag"] == "user" else "sys", turn_words(t), t) for t in log]
        for i, (role, words, t) in enumerate(turns):
            if role != "usr" or not words or i not in bounds:
                continue
            v, (f0, fL) = bounds[i]
            vs, ve = v["vad_start_s"], v["vad_end_s"]
            if min_turn_s is not None and (ve - vs) < min_turn_s:
                continue
            d_turn = rng.choice(delay_choices) if rng else delay_ms
            if stream is None:
                we = _words_with_ends(t)
            else:
                sw = stream["streams"].get(k, {}).get(str(i), [])
                we = [(w, (a - d_turn) if stream_clock == "delay" else own, a) for w, own, a in sw]
            events, n_seen = build_turn_events(we, f0, fL, d_turn, h_frames=h_frames, no_words=no_words)
            if not events:
                continue
            ctx = [(r, w) for (r, w, _) in turns[max(0, i - context_turns): i] if w]
            if stream is not None and "context" in stream:      # earlier user turns as the recogniser heard them
                sc = stream["context"].get(k, {})
                ctx = [(r, w) for r, w in ((turns[j][0], sc.get(str(j), []) if turns[j][0] == "usr" else turns[j][1])
                                           for j in range(max(0, i - context_turns), i)) if w]
            out.append(TimingExample(k, i, ctx, events, vs, ve, d_turn, n_seen, len(we)))
    return out


def vad_from_processed(processed: dict, dialogues: dict, keys: list[str] | None = None) -> tuple[dict, list[str]]:
    """Test-set bounds from the audio pipeline's processed json: the i-th user segment <-> the i-th user turn
    with words.  Dialogues whose counts disagree are skipped (same rule as fusion.text_events)."""
    vad, skipped = {}, []
    for k in (keys if keys is not None else list(processed)):
        if k not in processed or k not in dialogues:
            continue
        segs = [s for s in processed[k]["ch0"]["segments"] if s["turn"] == "user"]
        uturns = [i for i, t in enumerate(dialogues[k]["log"]) if t.get("tag") == "user" and turn_words(t)]
        if len(segs) != len(uturns):
            skipped.append(k); continue
        vad[k] = [{"turn_idx": i, "vad_start_s": s["start_time"], "vad_end_s": s["end_time"], "dropped": False}
                  for i, s in zip(uturns, segs)]
    return vad, skipped


# --------------------------------------------------------------------------- tokenisation
def get_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name_or_path)
    need = [t for t in (ROLE_SYS, ROLE_USR, TICK) if t not in tok.get_vocab()]
    if need:
        tok.add_special_tokens({"additional_special_tokens": [ROLE_SYS, ROLE_USR, TICK]})
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class TimingDataset(Dataset):
    """Each item: input_ids [L], stale [L], label_mask [L] (ticks + last sub-token of words of the current turn),
    labels [L], frames: list of frame indices at the masked positions (in order), tok_frame [L]: the delivery frame of
    every token (-1 for context-turn tokens and the role token).  With `audio` (src.tlm.audio_input.AudioSource) each
    item also carries audio [L, D] float16 = the dialogue's vector at tok_frame (zeros where -1 or no audio file): the
    early-fusion input of F3s / F3c.  `no_staleness`: every bucket = NA (the staleness-clock ablation)."""

    def __init__(self, examples: list[TimingExample], tokenizer, max_len: int = 1024, audio=None, no_staleness: bool = False):
        self.examples = examples
        self.tok = tokenizer
        self.max_len = max_len
        self.audio = audio
        self.no_staleness = no_staleness
        self.sys_id = tokenizer.convert_tokens_to_ids(ROLE_SYS)
        self.usr_id = tokenizer.convert_tokens_to_ids(ROLE_USR)
        self.tick_id = tokenizer.convert_tokens_to_ids(TICK)
        self._cache: dict[str, list[int]] = {}
        self.items = [self._encode(ex) for ex in examples]

    def _word_ids(self, w: str) -> list[int]:
        ids = self._cache.get(w)
        if ids is None:
            ids = self.tok.encode(" " + w, add_special_tokens=False) or [self.tok.unk_token_id or self.tok.eos_token_id]
            self._cache[w] = ids
        return ids

    def _encode(self, ex: TimingExample) -> dict:
        cur_ids, cur_st, cur_tf, mask_pos, mask_y, mask_f = [self.usr_id], [B_NA], [-1], [], [], []
        for kind, w, b, t, y in ex.events:
            ids = [self.tick_id] if kind == "tick" else self._word_ids(w)
            cur_ids.extend(ids); cur_st.extend([b] * len(ids)); cur_tf.extend([t] * len(ids))
            mask_pos.append(len(cur_ids) - 1); mask_y.append(y); mask_f.append(t)
        if len(cur_ids) > self.max_len:                 # very long turn: keep the tail
            cut = len(cur_ids) - self.max_len
            cur_ids, cur_st, cur_tf = cur_ids[cut:], cur_st[cut:], cur_tf[cut:]
            keep = [i for i, p in enumerate(mask_pos) if p - cut >= 0]
            mask_pos = [mask_pos[i] - cut for i in keep]; mask_y = [mask_y[i] for i in keep]; mask_f = [mask_f[i] for i in keep]
        budget = self.max_len - len(cur_ids)
        ctx_ids: list[int] = []
        for role, words in reversed(ex.context):
            seg = [self.sys_id if role == "sys" else self.usr_id]
            for w in words:
                seg.extend(self._word_ids(w))
            if len(seg) > budget:
                break
            ctx_ids = seg + ctx_ids; budget -= len(seg)
        off = len(ctx_ids)
        input_ids = ctx_ids + cur_ids
        stale = [B_NA] * off + cur_st
        tok_frame = [-1] * off + cur_tf
        L = len(input_ids)
        if self.no_staleness:
            stale = [B_NA] * L
        label_mask = torch.zeros(L, dtype=torch.bool); label_vec = torch.zeros(L, dtype=torch.float32)
        for p, y in zip(mask_pos, mask_y):
            label_mask[off + p] = True; label_vec[off + p] = float(y)
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long), "stale": torch.tensor(stale, dtype=torch.long),
                "label_mask": label_mask, "labels": label_vec, "frames": mask_f, "tok_frame": torch.tensor(tok_frame, dtype=torch.long)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        d = dict(self.items[i]); d["idx"] = i
        if self.audio is not None:
            tf = d["tok_frame"]
            a = torch.zeros(len(tf), self.audio.dim, dtype=torch.float16)
            v = self.audio.vectors(self.examples[i].dialogue)
            if v is not None:
                ok = tf >= 0
                a[ok] = v[tf[ok].clamp(max=len(v) - 1)]
            d["audio"] = a
        return d


class Collate:
    """Pad a batch to its longest sequence.  A class (not a closure) so DataLoader workers can pickle it on macOS,
    whose default start method is spawn."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        L = max(len(b["input_ids"]) for b in batch); B = len(batch)
        input_ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        stale = torch.full((B, L), B_NA, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        label_mask = torch.zeros((B, L), dtype=torch.bool); labels = torch.zeros((B, L), dtype=torch.float32)
        audio = torch.zeros((B, L, batch[0]["audio"].shape[1]), dtype=torch.float16) if "audio" in batch[0] else None
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            input_ids[i, :n] = b["input_ids"]; stale[i, :n] = b["stale"]; attn[i, :n] = 1
            label_mask[i, :n] = b["label_mask"]; labels[i, :n] = b["labels"]
            if audio is not None:
                audio[i, :n] = b["audio"]
        out = {"input_ids": input_ids, "stale": stale, "attention_mask": attn,
               "label_mask": label_mask, "labels": labels, "idx": [b["idx"] for b in batch]}
        if audio is not None:
            out["audio"] = audio
        return out


def make_collate(pad_id: int):
    return Collate(pad_id)


def label_stats(examples: list[TimingExample]) -> dict:
    n_tok = sum(len(e.events) for e in examples)
    n_pos = sum(ev[4] for e in examples for ev in e.events)
    n_tick = sum(1 for e in examples for ev in e.events if ev[0] == "tick")
    n_seen = sum(e.n_words_seen for e in examples); n_tot = sum(e.n_words_total for e in examples)
    return {"turns": len(examples), "scored_tokens": n_tok, "ticks": n_tick, "pos": n_pos,
            "pos_frac": (n_pos / n_tok) if n_tok else 0.0,
            "words_delivered_frac": (n_seen / n_tot) if n_tot else 0.0}


def subsample(examples: list, n: int | None, seed: int = 0) -> list:
    if n is None or n >= len(examples):
        return examples
    return random.Random(seed).sample(examples, n)


def render(ex: TimingExample, max_events: int = 40) -> str:
    """Human-readable stream for smoke checks."""
    parts = []
    for kind, w, b, t, y in ex.events[:max_events]:
        s = f"<s{b * 80}>" if kind == "tick" and b <= B_MAX else ("<s_none>" if kind == "tick" else w)
        parts.append(f"{s}[{b * 80 if b <= B_MAX else ('none' if b == B_NONE else 'na')}]{'*' if y else ''}")
    more = f" ... (+{len(ex.events) - max_events})" if len(ex.events) > max_events else ""
    return (f"{ex.dialogue} turn {ex.turn_idx} d={ex.delay_ms} vad {ex.vad_start_s:.2f}-{ex.vad_end_s:.2f}s "
            f"words {ex.n_words_seen}/{ex.n_words_total} delivered | " + " ".join(parts) + more)
