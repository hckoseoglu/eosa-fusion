"""A streaming transducer through the sherpa-onnx runtime over the USER channel of SpokenWOZ dialogues: the second recogniser of
exp8 (NVIDIA's cache-aware streaming FastConformer, Noroozi et al., arXiv 2312.17279; ONNX export of the k2 project, fetched by
src/setup/setup_streaming_asr.py).  It runs on CPU cores, one stream per core.

The audio is fed in 80 ms steps on the dialogue's own frame grid (step t = frame t = [t*80, (t+1)*80) ms from the start of the
wav, the grid of the audio pipeline and of the T-LM), and after every step the recogniser decodes whatever it is ready for.  It
is a CHUNKED model: it waits for a whole chunk (its look-ahead + 80 ms: 160 / 560 / 1120 ms for the 80 / 480 / 1040 ms models)
and then writes the text pieces of that chunk at once.  Two times are kept per piece: its OWN time (the model's time stamp =
the 80 ms encoder frame that emitted it) and the STEP after which it existed (what a live system has).  The whole channel is one
stream: nothing here knows a turn boundary.

    python -m src.asr.sherpa_transducer --audio_dir data/SpokenWOZ/audio_5700_test --ids results/selected_50_dialogues.txt \
        --model data/asr_models/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-480ms \
        --out output/asr/nemo_fc480/test50 [--workers 8] [--limit N]

Writes  <out>/tokens/<dialogue>.json  {"pieces": [...], "own_ms": [...], "step": [...], "decode_steps": [the step of every
                                       decode call], "n_audio_frames": T}
        <out>/words.json              {dialogue: [[text, own_ms, last_ms, confirmed_ms, pieces], ...]}  (words_from_pieces)
        <out>/meta.json               model, versions, chunk length; "rows": "times" names the row format for exp8
A dialogue whose tokens file exists is skipped (resume); words.json is rebuilt from every tokens file of <out>.

Words.  A piece with a leading space opens a word, the pieces after it continue it.  own_ms = the time stamp of the word's
first piece.  last_ms = the end of the step in which its last piece appeared.  confirmed_ms = the end of the first step by
which the recogniser has also decoded the frame AFTER that piece, so that the word is known to be complete -- the rule of the
first recogniser (src.asr.kyutai_stt: the next token shows it).  Decode call k (0-based) covers the encoder frames
[k*c, (k+1)*c), c = the chunk length in frames, so a word is confirmed in the step of its last piece unless that piece sits on
the last frame of a chunk.  meta.json counts the pieces that did not appear with the decode call of their own frame
("pieces_off_chunk"; 0 = the bookkeeping above holds).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import glob
import json
import math
import os
import time

FRAME_MS = 80
SAMPLE_RATE = 16000      # the model's rate; an 8 kHz channel is resampled by the runtime's own streaming resampler
_REC = None              # the recogniser of this process (one per worker)


def load(model: str, threads: int):
    import sherpa_onnx
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=f"{model}/tokens.txt", encoder=f"{model}/encoder.onnx", decoder=f"{model}/decoder.onnx", joiner=f"{model}/joiner.onnx",
        num_threads=threads, sample_rate=SAMPLE_RATE, feature_dim=80, decoding_method="greedy_search", enable_endpoint_detection=False)


@contextlib.contextmanager
def quiet_stderr():
    """The runtime announces its resampler on stderr once per stream (three lines per dialogue)."""
    keep, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(keep, 2); os.close(keep); os.close(null)


def transcribe_one(rec, wav: str, channel: int, tail_frames: int) -> dict:
    """One channel of a wav, fed step by step -> every text piece with its own time and the step after which it existed."""
    import numpy as np
    import soundfile as sf
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    step = sr * FRAME_MS // 1000
    assert step * 1000 == sr * FRAME_MS, sr
    T = math.ceil(len(y) / step)
    x = np.zeros((T + tail_frames) * step, dtype=np.float32)   # zeros complete the last frame and flush the last words
    x[:len(y)] = y[:, channel]
    s = rec.create_stream()
    pieces, own, at, dec = [], [], [], []
    for t in range(T + tail_frames):
        if t == 0:
            with quiet_stderr():
                s.accept_waveform(sr, x[:step])
        else:
            s.accept_waveform(sr, x[t * step:(t + 1) * step])
        if t == T + tail_frames - 1:
            s.input_finished()
        n = len(dec)
        while rec.is_ready(s):
            rec.decode_stream(s); dec.append(t)
        if len(dec) > n:
            toks = rec.tokens(s)
            if len(toks) > len(pieces):
                ts = rec.timestamps(s)
                for i in range(len(pieces), len(toks)):
                    pieces.append(toks[i]); own.append(round(ts[i] * 1000)); at.append(t)
    assert pieces == list(rec.tokens(s)), f"{wav}: the hypothesis changed after it was written"
    return {"pieces": pieces, "own_ms": own, "step": at, "decode_steps": dec, "n_audio_frames": T}


def chunk_frames(rec_out: dict) -> int | None:
    """The chunk length in frames: the usual number of steps between two decode calls of a stream."""
    d = rec_out["decode_steps"]
    gaps = collections.Counter(b - a for a, b in zip(d, d[1:]) if b > a)
    return gaps.most_common(1)[0][0] if gaps else None


def words_from_pieces(r: dict, chunk: int) -> tuple:
    """-> ([[text, own_ms, last_ms, confirmed_ms, pieces], ...], number of pieces off their chunk).  See the module header."""
    dec, out, cur, off = r["decode_steps"], [], None, 0

    def close(w):
        k = (w["last_own"] // FRAME_MS + 1) // chunk          # the decode call that covers the frame after the last piece
        conf = max(dec[k] if k < len(dec) else dec[-1], w["last_step"])
        out.append([w["text"], w["own"], (w["last_step"] + 1) * FRAME_MS, (conf + 1) * FRAME_MS, w["n"]])

    for p, o, st in zip(r["pieces"], r["own_ms"], r["step"]):
        k = o // FRAME_MS // chunk
        off += k >= len(dec) or dec[k] != st
        if p in ("<unk>", "<blk>"):
            continue
        if p[:1] in (" ", "▁") or cur is None:
            if cur:
                close(cur)
            cur = dict(text=p.strip(" ▁"), own=o, last_own=o, last_step=st, n=1)
        else:
            cur["text"] += p; cur["last_own"] = o; cur["last_step"] = st; cur["n"] += 1
    if cur:
        close(cur)
    return [w for w in out if w[0]], off


def _init(model, threads):
    global _REC
    _REC = load(model, threads)


def _job(a):
    k, wav, out, channel, tail_frames = a
    r = transcribe_one(_REC, wav, channel, tail_frames)
    json.dump(r, open(out + ".part", "w"))
    os.replace(out + ".part", out)
    return k, r["n_audio_frames"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio_dir", required=True, help="folder with <dialogue>.wav")
    ap.add_argument("--ids", default=None, help="dialogue id list (one per line); default: every wav of --audio_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, help="folder with encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt")
    ap.add_argument("--channel", type=int, default=0, help="0 = user (the pipeline's channel order)")
    ap.add_argument("--tail_s", type=float, default=2.0, help="silence fed after the audio so the last words come out (>= one chunk)")
    ap.add_argument("--workers", type=int, default=1, help="processes, one recogniser and one stream each")
    ap.add_argument("--threads", type=int, default=1, help="runtime threads per recogniser")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import sherpa_onnx
    ids = [l.strip() for l in open(args.ids) if l.strip()] if args.ids else \
        sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(args.audio_dir, "*.wav")))
    ids = ids[:args.limit] if args.limit else ids
    os.makedirs(os.path.join(args.out, "tokens"), exist_ok=True)
    todo = [k for k in ids if not os.path.exists(os.path.join(args.out, "tokens", f"{k}.json"))]
    missing = [k for k in todo if not os.path.exists(os.path.join(args.audio_dir, f"{k}.wav"))]
    assert not missing, f"no wav for {missing[:5]} ... in {args.audio_dir}"
    print(f"sherpa_transducer: {len(ids)} dialogues, {len(todo)} to transcribe, {args.workers} worker(s), model {args.model}", flush=True)
    tail = math.ceil(args.tail_s * 1000 / FRAME_MS)
    jobs = [(k, os.path.join(args.audio_dir, f"{k}.wav"), os.path.join(args.out, "tokens", f"{k}.json"), args.channel, tail) for k in todo]
    t0, audio_s, done = time.time(), 0.0, 0

    def progress(T):
        nonlocal audio_s, done
        audio_s += T * FRAME_MS / 1000; done += 1
        if done % 10 == 0 or done == len(jobs):
            el = time.time() - t0
            print(f"  {done}/{len(jobs)} dialogues, {audio_s / 60:.1f} min of audio in {el / 60:.1f} min ({audio_s / max(el, 1e-9):.1f}x real time)", flush=True)

    if jobs and args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.model, args.threads)) as pool:
            for _, T in pool.imap_unordered(_job, jobs):
                progress(T)
    elif jobs:
        _init(args.model, args.threads)
        for j in jobs:
            progress(_job(j)[1])

    recs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(args.out, "tokens", "*.json")))}
    chunks = collections.Counter(c for c in map(chunk_frames, recs.values()) if c)
    assert len(chunks) == 1, f"streams with different chunk lengths: {dict(chunks)}"
    chunk = next(iter(chunks))
    words, off = {}, 0
    for k, r in recs.items():
        words[k], n = words_from_pieces(r, chunk)
        off += n
    json.dump(words, open(os.path.join(args.out, "words.json"), "w"))
    meta = {"engine": "sherpa_transducer", "rows": "times", "model": os.path.basename(os.path.normpath(args.model)),
            "sherpa_onnx": sherpa_onnx.__version__, "frame_ms": FRAME_MS, "chunk_frames": chunk, "tail_frames": tail,
            "channel": args.channel, "threads": args.threads, "dialogues": len(words), "words": sum(len(v) for v in words.values()),
            "pieces": sum(len(r["pieces"]) for r in recs.values()), "pieces_off_chunk": off,
            "note": f"a streaming transducer that writes its text in chunks of {chunk * FRAME_MS} ms; run on cpu, sherpa-onnx {sherpa_onnx.__version__}"}
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print("sherpa_transducer:", json.dumps(meta))


if __name__ == "__main__":
    main()
