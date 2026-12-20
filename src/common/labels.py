"""User-turn runs and EPA frame labels on the audio pipeline's 12.5 Hz grid (from a dump's `aligned_labels`)."""
from __future__ import annotations

import numpy as np

from .metrics import USER_ID


def user_runs(aligned: np.ndarray):
    """[(first_frame, last_frame)] of every run of user frames = every user turn, in order."""
    runs, inside = [], False
    for i, v in enumerate(aligned):
        if v == USER_ID and not inside:
            s = i; inside = True
        elif v != USER_ID and inside:
            runs.append((s, i - 1)); inside = False
    if inside:
        runs.append((s, len(aligned) - 1))
    return runs


def frame_labels(aligned: np.ndarray, h_frames: int = 12, min_turn_frames: int = 25):
    """y[T]: 1 inside the last h_frames of a user turn (EPA Eq. 2), 0 elsewhere; m[T]: loss mask = user-turn frames of
    turns at least min_turn_frames long (EPA masks turns shorter than 2 s)."""
    T = len(aligned)
    y = np.zeros(T, dtype=np.float32); m = np.zeros(T, dtype=bool)
    for a, b in user_runs(aligned):
        L = b - a + 1
        if L < min_turn_frames:
            continue
        m[a:b + 1] = True
        y[max(a, b - h_frames + 1):b + 1] = 1.0
    return y, m
