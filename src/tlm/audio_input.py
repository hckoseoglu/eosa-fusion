"""Per-frame audio vectors for the early-fusion T-LMs (exp7, F3s / F3c): one [T, 1024] float16 tensor per dialogue on the
audio pipeline's 80 ms grid, looked up by the delivery frame of every token (src.tlm.data.TimingDataset).

  state  the frozen matched audio model's pre-head state (both stream encoders' outputs, 1024-d) from the files
         src/train/audio.py writes: <dir>/<dialogue>.pt with key "latent" (the full test dump, latent_<run>_traindev/,
         or the block-A export latent_<run>_<split>_A<A>/)
  mimi   the frozen Mimi codec's quantised embeddings decoded from the cached codes (output/audio_codes/<split>/<k>.pt,
         "codes" [2 channels, 8 codebooks, T]): 512-d per channel, user then system, 1024-d -- exactly the input the
         audio transformer gets (src/models/mimi.py decode_codes), no task-trained audio block before the join

Vectors are cached per dialogue; `preload(keys)` fills the cache for a training split (~4 MB per dialogue, 17 GB for the
4,700 train/dev dialogues, so the training job holds them in RAM instead of re-reading files for every example).
"""
from __future__ import annotations

import os
import time

import torch

DIM = 1024


def find(dirs, k):
    for d in dirs:
        p = os.path.join(d, f"{k}.pt")
        if os.path.exists(p):
            return p
    return None


class AudioSource:
    kind = ""
    dim = DIM

    def __init__(self):
        self._cache: dict[str, torch.Tensor] = {}
        self.missing: set[str] = set()

    def _load(self, k) -> torch.Tensor | None:
        raise NotImplementedError

    def vectors(self, k) -> torch.Tensor | None:
        """[T, 1024] float16 (cpu) or None when the dialogue has no audio file (every token then gets a zero vector)."""
        if k in self._cache:
            return self._cache[k]
        if k in self.missing:
            return None
        v = self._load(k)
        if v is None:
            self.missing.add(k)
        else:
            self._cache[k] = v
        return v

    def preload(self, keys, log=print):
        t0 = time.time()
        for k in keys:
            self.vectors(k)
        n = sum(1 for k in keys if k in self._cache)
        log(f"audio {self.kind}: {n} / {len(set(keys))} dialogues preloaded ({sum(v.numel() * 2 for v in self._cache.values()) / 1e9:.1f} GB, "
            f"{time.time() - t0:.0f} s)" + (f"; {len(self.missing)} without audio" if self.missing else ""))


class StateSource(AudioSource):
    kind = "state"

    def __init__(self, dirs):
        super().__init__()
        self.dirs = [d for d in dirs if d]

    def _load(self, k):
        p = find(self.dirs, k)
        if p is None:
            return None
        return torch.load(p, map_location="cpu", weights_only=False)["latent"].to(torch.float16)


class MimiSource(AudioSource):
    kind = "mimi"
    MODEL_REPO = "kyutai/mimi"

    def __init__(self, codes_dirs, device="cpu"):
        super().__init__()
        from transformers import MimiModel   # the frozen quantizer only: bit-identical to the audio pipeline's decode_codes
        self.dirs = [d for d in codes_dirs if d]   # (src/models/mimi.py), without importing the authors' model registry (moshi)
        self.device = torch.device(device)
        self.quantizer = MimiModel.from_pretrained(self.MODEL_REPO).quantizer.to(self.device).eval()

    def _load(self, k):
        p = find(self.dirs, k)
        if p is None:
            return None
        codes = torch.load(p, map_location="cpu")["codes"].long()          # [2 channels, nq = 8, T]
        with torch.no_grad():
            emb = self.quantizer.decode(codes.to(self.device)).float().cpu()   # [2, 512, T]
        return emb.permute(2, 0, 1).reshape(emb.shape[2], -1).to(torch.float16)   # [T, 1024]: user 512 | system 512


def make_source(kind, dirs=(), device="cpu"):
    """kind: "none" / "state" / "mimi"; dirs: latent dirs (state) or codes dirs (mimi)."""
    if kind in (None, "", "none"):
        return None
    if kind == "state":
        return StateSource(dirs)
    if kind == "mimi":
        return MimiSource(dirs, device)
    raise ValueError(f"unknown audio input kind {kind!r}")
