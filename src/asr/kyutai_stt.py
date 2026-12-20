"""Kyutai's streaming recogniser (Delayed Streams Modeling, Zeghidour et al., arXiv 2509.08753) over the USER channel of
SpokenWOZ dialogues: the text stream a live system would get.

One 80 ms audio frame in, one text token out, on the dialogue's own frame grid: frame t covers [t*80, (t+1)*80) ms from the
start of the wav, the grid of the audio pipeline and of the T-LM.  The model writes its text stream a fixed 0.5 s behind the
audio (config `stt_config.audio_delay_seconds`): the token of step t belongs to the audio at (t*80 ms - 0.5 s) and exists once
frame t has been heard, i.e. at the END of frame t.  The whole channel is one stream: nothing here knows a turn boundary.

    python -m src.asr.kyutai_stt --audio_dir data/SpokenWOZ/audio_5700_test --ids results/selected_50_dialogues.txt \
        --out output/asr/kyutai_stt1b/test50 [--device auto] [--batch 1] [--limit N]

Writes  <out>/tokens/<dialogue>.pt  {"tokens": int16 [S] one text token per step (S = audio frames + flush frames),
                                     "heads": float16 [S, n_heads, 6] the checkpoint's extra end-of-turn heads (softmax),
                                     "n_audio_frames": T}
        <out>/words.json            {dialogue: [[text, boundary_frame, first_frame, last_frame], ...]} (words_from_tokens)
        <out>/meta.json             model repository, versions, device, delay, restarts
        <out>/resets.json           {dialogue: [[step, "turn" | "guard"], ...]} the restarts of every stream (see below)
A dialogue whose tokens file exists is skipped (resume); words.json is rebuilt from every tokens file of <out>.
--shard i/n: this process takes every n-th dialogue (i = 0 .. n-1) of the work that is left, so n processes can share a CPU
machine (one stream costs one core and ~3 GB); run the command once more without --shard at the end: nothing is left to
transcribe, the model is not loaded, and words.json / meta.json are written from all tokens files.

Token conventions (Kyutai's scripts/stt_from_file_pytorch.py): id 0 = word boundary ("end of padding", written in the frame
where a word starts), id 3 = padding, ids > 3 = SentencePiece text pieces ("▁" opens a word), one per frame.

Restarts (both OFF by default = the released model as it is).  The decoder reads its own text history, and on a spelled name
or a dictated number it can fall into a repetition loop that lasts to the end of the recording (13 Dec 2026: 131 of the 984
test dialogues; the same failure is issue 175 of kyutai-labs/delayed-streams-modeling).  The package has no option against
it, but it can restart one stream of a batch (LMGen.reset_streaming(mask)): the text history and the attention cache of that
stream are emptied, as at the start of a recording, while the codec keeps running.  Two uses:
  --reset_frames F.json   {dialogue: [step, ...]}: restart before these steps.  exp8 gives the steps 1 s into every system turn,
                          which is what Kyutai's maintainers suggest for a dialogue system (kyutai-labs/unmute issue 168).
  --loop_guard N          restart a stream once it has written more than N text pieces in a row (no boundary, no padding, no
                          word-opening piece between them).  Ours; a normal word has 1-12 pieces.
Every restart is stored with its step in the tokens file ("resets") and counted in meta.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import torch

os.environ.setdefault("NO_TORCH_COMPILE", "1")   # moshi wraps small functions in torch.compile at import: unsupported on Python
# 3.14 (the laptop venv) and broken under dynamo in the cluster container (src/hpc/common.sh sets the same); eager is exact

FRAME_RATE = 12.5
BOUNDARY_ID = 0          # "end of padding": a new word starts in this frame
MAX_SPECIAL_ID = 3       # ids <= 3 carry no text (0 boundary, 3 padding, 1 / 2 unused specials)
DEFAULT_REPO = "kyutai/stt-1b-en_fr-candle"   # same weights as kyutai/stt-1b-en_fr plus the 4 extra heads (semantic VAD)


def pick_device(name: str) -> str:
    """cuda when there is one, else cpu.  NOT mps: on Apple's GPU (torch 2.9.1, moshi 0.2.13, float32) the model wrote the
    same token in every frame (12 Dec 2026, MUL0001), while the cpu gave the right transcript; the cpu runs at ~0.4x real
    time per stream, so anything beyond a few dialogues belongs on the cluster."""
    if name == "mps":
        raise SystemExit("kyutai_stt: mps gives a wrong token stream for this model (see pick_device); use cpu or cuda")
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def load_models(repo: str, device: str):
    """-> (mimi, lm_gen, tokenizer, info).  bfloat16 on cuda (Kyutai's reference script), float32 elsewhere."""
    import moshi.models
    info = moshi.models.loaders.CheckpointInfo.from_hf_repo(repo)
    mimi = info.get_mimi(device=device)
    lm = info.get_moshi(device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)      # greedy: the stream is deterministic on one device
    return mimi, lm_gen, info.get_text_tokenizer(), info


def read_channel(path: str, channel: int, sr_out: int) -> torch.Tensor:
    """One channel of a wav as float32 [N] at sr_out (SpokenWOZ: 8 kHz stereo, channel 0 = user)."""
    import soundfile as sf
    import torchaudio
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    w = torch.from_numpy(y[:, channel].copy())
    return w if sr == sr_out else torchaudio.functional.resample(w, sr, sr_out)


@torch.no_grad()
def transcribe_batch(waves: list, mimi, lm_gen, flush_frames: int, device: str, reset_frames=None, loop_guard=None,
                     opens=None):
    """waves: float32 [N_i] at mimi.sample_rate.  Every stream is fed frame by frame from its first sample (no silence
    prefix), then zeros.  -> per stream (tokens int16 [T_i + flush], heads float16 [T_i + flush, H, 6] | None, T_i,
    restarts [[step, "turn" | "guard"], ...]).
    reset_frames: per stream the steps before which its language model is restarted; loop_guard: restart a stream that has
    written more than this many pieces in a row (opens: bool [vocabulary], True for a piece that opens a word).  See the
    module text."""
    fs = mimi.frame_size
    n_frames = [math.ceil(len(w) / fs) for w in waves]
    S = max(n_frames) + flush_frames
    x = torch.zeros(len(waves), 1, S * fs)
    for i, w in enumerate(waves):
        x[i, 0, :len(w)] = w
    toks, heads = [], []
    has_heads = len(lm_gen.lm_model.extra_heads) > 0
    B = len(waves)
    at = [set(int(f) for f in r) for r in reset_frames] if reset_frames is not None else None
    run = torch.zeros(B, dtype=torch.long)          # pieces written in a row inside the current word (loop_guard)
    resets = [[] for _ in waves]
    with mimi.streaming(B), lm_gen.streaming(B):
        for s in range(S):
            if at is not None or loop_guard is not None:
                guard = run > loop_guard if loop_guard is not None else torch.zeros(B, dtype=torch.bool)
                mask = guard | torch.tensor([at is not None and s in at[i] for i in range(B)])
                if mask.any():                      # the language model only: the codec's own streaming state is kept
                    lm_gen.reset_streaming(mask.to(device))
                    run[mask] = 0
                    for i in mask.nonzero().flatten().tolist():
                        resets[i].append([s, "guard" if guard[i] else "turn"])
            codes = mimi.encode(x[:, :, s * fs:(s + 1) * fs].to(device))
            out = lm_gen.step_with_extra_heads(codes) if has_heads else lm_gen.step(codes)
            assert out is not None, "the recogniser returned no token for a step (unexpected for a zero-delay text stream)"
            if has_heads:
                tk, hs = out
                heads.append(torch.stack([h[:, 0].float().cpu() for h in hs], dim=1))    # [B, H, 6]
            else:
                tk = out
            toks.append(tk[:, 0, 0].cpu())
            if loop_guard is not None:
                t = toks[-1].long()
                piece = t > MAX_SPECIAL_ID
                run = torch.where(piece & ~opens[t.clamp(0, len(opens) - 1)], run + 1, piece.long())
    toks = torch.stack(toks, dim=1)                                    # [B, S]
    heads = torch.stack(heads, dim=1) if has_heads else None           # [B, S, H, 6]
    res = []
    for i, T in enumerate(n_frames):
        n = T + flush_frames
        res.append((toks[i, :n].to(torch.int16), heads[i, :n].to(torch.float16) if heads is not None else None, T,
                    [r for r in resets[i] if r[0] < n]))
    return res


def words_from_tokens(tokens, tokenizer) -> list:
    """The token stream of one channel -> [[text, boundary_frame, first_frame, last_frame], ...] in emission order.
    A word = a piece that opens with "▁" plus the pieces that follow it; first / last_frame = the steps of its first and
    last piece; boundary_frame = the step of the boundary token that announced it (-1 when two words share one boundary,
    which Kyutai's script calls rare: words said so fast that the boundary is omitted).  text keeps the recogniser's own
    capitalisation and punctuation."""
    words, cur, boundary = [], None, -1
    for f, tk in enumerate(int(t) for t in tokens):
        if tk == BOUNDARY_ID:
            boundary = f
            continue
        if tk <= MAX_SPECIAL_ID:
            continue
        piece = tokenizer.id_to_piece(tk)
        if piece.startswith("▁") or cur is None:
            if cur is not None:
                words.append(cur)
            cur = {"ids": [tk], "boundary": boundary, "first": f, "last": f}
            boundary = -1
        else:
            cur["ids"].append(tk); cur["last"] = f
    if cur is not None:
        words.append(cur)
    return [[tokenizer.decode(w["ids"]), w["boundary"], w["first"], w["last"]] for w in words]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio_dir", required=True, help="folder with <dialogue>.wav")
    ap.add_argument("--ids", default=None, help="dialogue id list (one per line); default: every wav of --audio_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--channel", type=int, default=0, help="0 = user (the pipeline's channel order)")
    ap.add_argument("--flush_s", type=float, default=1.0, help="silence fed after the audio so the last words come out (>= the delay)")
    ap.add_argument("--batch", type=int, default=1, help="dialogues per batch (sorted by length; zeros pad the shorter ones)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default=None, help="i/n: take every n-th remaining dialogue, starting at the i-th (parallel processes)")
    ap.add_argument("--reset_frames", default=None, help="json {dialogue: [step, ...]}: restart the language model before these steps")
    ap.add_argument("--loop_guard", type=int, default=None, help="restart a stream after more than N text pieces in a row")
    args = ap.parse_args()

    device = pick_device(args.device)
    ids = [l.strip() for l in open(args.ids) if l.strip()] if args.ids else \
        sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.audio_dir, "*.wav")))
    ids = ids[:args.limit] if args.limit else ids
    os.makedirs(os.path.join(args.out, "tokens"), exist_ok=True)
    todo = [k for k in ids if not os.path.exists(os.path.join(args.out, "tokens", f"{k}.pt"))]
    missing = [k for k in todo if not os.path.exists(os.path.join(args.audio_dir, f"{k}.wav"))]
    assert not missing, f"no wav for {missing[:5]} ... in {args.audio_dir}"
    print(f"kyutai_stt: {len(ids)} dialogues, {len(todo)} to transcribe, device {device}, repo {args.repo}", flush=True)

    import moshi.models
    import soundfile as sf
    info = moshi.models.loaders.CheckpointInfo.from_hf_repo(args.repo)
    delay_s = float(info.stt_config.get("audio_delay_seconds", 0.0))
    assert info.stt_config.get("audio_silence_prefix_seconds", 0.0) == 0.0
    flush = math.ceil(max(args.flush_s, delay_s) * FRAME_RATE)
    wav = {k: os.path.join(args.audio_dir, f"{k}.wav") for k in todo}
    seconds = {k: sf.info(wav[k]).duration for k in todo}
    order = sorted(todo, key=lambda k: (seconds[k], k))            # similar lengths share a batch; the audio is read per batch
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        order = order[i::n]
        print(f"kyutai_stt: shard {i} of {n}: {len(order)} dialogues", flush=True)
    if order:
        mimi, lm_gen, tokenizer, _ = load_models(args.repo, device)
        assert abs(mimi.frame_rate - FRAME_RATE) < 1e-9
    else:
        tokenizer = info.get_text_tokenizer()                       # nothing to transcribe: only words.json / meta.json are rebuilt
    reset_at = json.load(open(args.reset_frames)) if args.reset_frames else None
    opens = None
    if args.loop_guard is not None:
        opens = torch.tensor([tokenizer.id_to_piece(i).startswith("▁") for i in range(tokenizer.get_piece_size())])
    t0, audio_s = time.time(), 0.0
    for b in range(0, len(order), args.batch):
        keys = order[b:b + args.batch]
        waves = [read_channel(wav[k], args.channel, mimi.sample_rate) for k in keys]
        out = transcribe_batch(waves, mimi, lm_gen, flush, device, loop_guard=args.loop_guard, opens=opens,
                               reset_frames=[reset_at.get(k, []) for k in keys] if reset_at is not None else None)
        for k, (tok, heads, T, resets) in zip(keys, out):
            rec = {"tokens": tok, "n_audio_frames": T, "resets": resets}
            if heads is not None:
                rec["heads"] = heads
            torch.save(rec, os.path.join(args.out, "tokens", f"{k}.pt"))
            audio_s += T / FRAME_RATE
        el = time.time() - t0
        print(f"  {min(b + args.batch, len(order))}/{len(order)} dialogues, {audio_s / 60:.1f} min of audio in {el / 60:.1f} min "
              f"({audio_s / max(el, 1e-9):.1f}x real time)", flush=True)

    if args.shard:
        print("kyutai_stt: shard done (run once more without --shard to write words.json / meta.json)")
        return
    words, resets, n_resets = {}, {}, {"turn": 0, "guard": 0}
    for p in sorted(glob.glob(os.path.join(args.out, "tokens", "*.pt"))):
        rec = torch.load(p)
        words[os.path.basename(p)[:-3]] = words_from_tokens(rec["tokens"], tokenizer)
        resets[os.path.basename(p)[:-3]] = rec.get("resets", [])
        for _, kind in rec.get("resets", []):
            n_resets[kind] += 1
    json.dump(resets, open(os.path.join(args.out, "resets.json"), "w"))
    json.dump(words, open(os.path.join(args.out, "words.json"), "w"))
    import moshi
    meta = {"repo": args.repo, "delay_s": delay_s, "frame_rate": FRAME_RATE, "flush_frames": flush, "channel": args.channel,
            "device": device, "dtype": "bfloat16" if device == "cuda" else "float32", "torch": torch.__version__,
            "moshi": moshi.__version__, "dialogues": len(words), "words": sum(len(v) for v in words.values()),
            "reset_frames": args.reset_frames, "loop_guard": args.loop_guard, "restarts": n_resets}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print("kyutai_stt:", json.dumps(meta))


if __name__ == "__main__":
    main()
