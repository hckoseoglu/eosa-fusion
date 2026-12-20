"""Frame-aligned inputs of the fusion rungs F1 / F2 (exp7): for one dialogue, the two frozen backbones' logits and states on
the audio pipeline's 80 ms grid.  Sources, all keyed by dialogue id:

  audio  <audio dir>/<k>.pt   the pipeline's dump: probs [T, n_heads] (column `audio_head` = the cell's horizon),
                              aligned_labels [T]; latent [T, 1024] float16 (the pre-head state = both stream encoders'
                              final outputs) in a FULL dump, or in a separate <latent dir>/<k>.pt written by
                              src/train/audio.py (train/dev, where the dump itself is slim)
  text   frame_probs.pt       src.tlm.evaluate: {k: float16 [T]} (0 where the T-LM made no decision)
         <states dir>/<k>.pt  src.tlm.evaluate --states_dir: state [T, 768] float16, has_decision [T] bool

Nothing is copied or merged: a cell's data set is a list of ids plus these sources, loaded one dialogue at a time
(the full train split is ~30 GB of states).  Lengths are cut to the shortest source (they differ by at most a frame).
"""
from __future__ import annotations

import os

import numpy as np
import torch

from src.fusion.head import logit


def find(dirs, k):
    """The first <dir>/<k>.pt that exists, or None."""
    for d in dirs:
        p = os.path.join(d, f"{k}.pt")
        if os.path.exists(p):
            return p
    return None


class CellSources:
    def __init__(self, audio_dirs, audio_head, tlm_probs, state_dirs, latent_dirs=()):
        """tlm_probs: the dict loaded from frame_probs.pt (test) or merged_frame_probs.pt (train/dev), or several merged."""
        self.audio_dirs, self.audio_head = list(audio_dirs), int(audio_head)
        self.tlm_probs, self.state_dirs, self.latent_dirs = tlm_probs, list(state_dirs), list(latent_dirs)

    def has(self, k) -> bool:
        return k in self.tlm_probs and find(self.audio_dirs, k) is not None and find(self.state_dirs, k) is not None

    def available(self, ids):
        return [k for k in ids if self.has(k)]

    def load(self, k) -> dict:
        a = torch.load(find(self.audio_dirs, k), map_location="cpu", weights_only=False)
        if "latent" in a:
            lat = a["latent"]
        else:
            p = find(self.latent_dirs, k)
            assert p is not None, f"{k}: no latent in the audio dump and no latent file in {self.latent_dirs}"
            lat = torch.load(p, map_location="cpu", weights_only=False)["latent"]
        s = torch.load(find(self.state_dirs, k), map_location="cpu", weights_only=False)
        probs = a["probs"]
        head = self.audio_head if probs.shape[1] > 1 else 0   # a slim per-horizon dump has one column
        assert head < probs.shape[1], f"{k}: audio head {head} but the dump has {probs.shape[1]} columns"
        al = a["aligned_labels"].numpy()
        pa = probs[:, head].float().numpy()
        pt = self.tlm_probs[k].float().numpy()
        T = min(len(al), len(pa), len(pt), len(lat), len(s["state"]))
        return {"key": k, "aligned": al[:T],
                "a_logit": logit(pa[:T]).astype(np.float32), "t_logit": logit(pt[:T]).astype(np.float32),
                "a_state": lat[:T].to(torch.float16), "t_state": s["state"][:T].to(torch.float16),
                "t_has": s["has_decision"][:T].numpy()}


def windows(x: torch.Tensor, K: int) -> torch.Tensor:
    """x [T, D] -> [T, K, D]: row t holds frames t-K+1 .. t (zeros before the start): the causal input of F2."""
    pad = torch.zeros(K - 1, x.shape[1], dtype=x.dtype, device=x.device)
    return torch.cat([pad, x], 0).unfold(0, K, 1).permute(0, 2, 1)
