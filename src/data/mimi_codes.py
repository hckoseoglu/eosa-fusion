"""Cached Mimi codes for training the audio EPA model.

The authors' loader opens the audio of every 40 s training window and runs the frozen Mimi encoder on it, every item,
every epoch (50 epochs).  Mimi is frozen, so `cache_codes` encodes every dialogue ONCE (both channels, whole
dialogue, the same chunked causal encode the inference path uses) and stores the 8 integer code streams; the loader
then slices the window's frames (`load_codes_window`) and the model only runs the quantizer's decode
(`mimi.decode_codes`), which is what the encoder path does after encoding.  Two consequences, both deliberate:
training features now carry the dialogue's left context like the inference features (the authors' windows started
cold at a turn start), and a window start that is not frame-aligned is rounded to the nearest 80 ms frame.

    <codes_dir>/<dialogue>.pt = {"codes": int16 [num_channels, num_quantizers, T_frames], "freq": 12.5}
"""
from __future__ import annotations

import json
import os

import torch


def load_codes_window(codes_dir: str, key: str, start_time: float, n_frames: int, freq: float = 12.5):
    """The window [start_time, start_time + n_frames / freq) of a cached dialogue as long codes [C, nq, n_frames]."""
    codes = torch.load(os.path.join(codes_dir, f"{key}.pt"))["codes"]
    s = int(round(start_time * freq))
    w = codes[:, :, s:s + n_frames]
    if w.shape[-1] < n_frames:   # window past the dialogue's last frame (rare: 10 s offset in the window picker): hold the last frame
        pad = w[:, :, -1:].expand(-1, -1, n_frames - w.shape[-1]) if w.shape[-1] else torch.zeros(codes.shape[0], codes.shape[1], n_frames, dtype=codes.dtype)
        w = torch.cat([w, pad], dim=-1)
    return w.long()


def mimi_encoder(device="auto", num_quantizers=8, model_repo="kyutai/mimi", target_sr=24000):
    """The authors' Mimi feature extractor (src/models/mimi.py) with the settings of the EPA configs."""
    from easydict import EasyDict

    from src.models.mimi import mimi
    from src.tlm.model import pick_device

    cfg = EasyDict({"data": {"audio_params": {"model_repo": model_repo, "target_sr": target_sr, "upsample": False,
                                              "num_quantisers": num_quantizers}},
                    "run_params": {"device": pick_device(device)}})
    return mimi(cfg)


def cache_codes(processed_json: str, audio_dir: str, out_dir: str, device="auto", sr=8000, target_sr=24000,
                limit: int | None = None, ids=None):
    """Encode every dialogue of `processed_json` whose wav is in `audio_dir` (SpokenWOZ stereo: channel 0 = user,
    channel 1 = system, as the pipeline splits them) and write <out_dir>/<key>.pt.  Resumable: existing files are kept."""
    import torchaudio

    from src.data.data_processing import resample_audio

    enc = mimi_encoder(device, target_sr=target_sr)
    keys = sorted(json.load(open(processed_json)))
    if ids is not None:
        keys = [k for k in keys if k in set(ids)]
    if limit:
        keys = keys[:limit]
    os.makedirs(out_dir, exist_ok=True)
    done = skipped = 0
    for i, k in enumerate(keys):
        out = os.path.join(out_dir, f"{k}.pt")
        if os.path.exists(out):
            skipped += 1
            continue
        wav = os.path.join(audio_dir, f"{k}.wav")
        y, y_sr = torchaudio.load(wav)                       # [2, T] at 8 kHz
        assert y_sr == sr and y.shape[0] == 2, f"{k}: {y.shape} @ {y_sr} Hz"
        y = resample_audio(y, sr, target_sr)                 # the pipeline's resampler (torchaudio), both channels
        with torch.no_grad():
            codes = enc(y, return_codes=True)                # [2, nq, T_frames], chunked causal encode
        torch.save({"codes": codes.to(torch.int16).cpu(), "freq": 12.5}, out)
        done += 1
        if done % 100 == 0:
            print(f"cache_codes: {done} encoded, {skipped} existed, {len(keys) - i - 1} to go", flush=True)
    print(f"cache_codes: {done} encoded, {skipped} existed -> {out_dir}")
    return done, skipped
