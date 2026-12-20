"""The fixed-timer baseline: no model, no words, no audio.

Rule: `tau` seconds after a user turn starts (first frame of the VAD-refined turn), say "the turn ends within h"
and stay on until the turn ends.  Implemented as a per-frame score p = (time since the turn started) / 8 s, so the
EPA threshold sweep is a sweep over tau = 8 s * thr and the timer is scored by exactly the same code as the models.
Its HEA is a property of the turn-length distribution alone: at horizon h it equals the share of scored turns
longer than tau + h - one frame (turns shorter than that can never be hit), which is why it is a strong baseline
at long horizons.  Experiment: src/experiments/exp3_timer.py.
"""
import numpy as np

from src.common.labels import user_runs

SCALE_S = 8.0


def timer_probs(aligned: np.ndarray, freq: float = 12.5, scale_s: float = SCALE_S) -> np.ndarray:
    """p[t] = (frames since the user turn started, counting this one) / freq / scale_s, 0 outside user turns."""
    p = np.zeros(len(aligned), dtype=np.float32)
    for s, e in user_runs(aligned):
        p[s:e + 1] = np.minimum((np.arange(e - s + 1) + 1) / freq / scale_s, 1.0)
    return p
