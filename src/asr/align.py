"""Recognised words against the dataset transcript: normalisation, assignment to user turns, word alignment.

Used by src/experiments/exp8_streaming_asr.py.  Nothing here touches a model.
"""
from __future__ import annotations

import bisect


def clean(text: str) -> str:
    """A recognised word as the T-LM reads words: lower case, no punctuation at either end ("Okay," -> "okay",
    "I'm" -> "i'm", "11:15." -> "11:15").  "" when nothing is left."""
    t = text.lower().replace("’", "'")
    a, b = 0, len(t)
    while a < b and not t[a].isalnum():
        a += 1
    while b > a and not t[b - 1].isalnum():
        b -= 1
    return t[a:b]


NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
NUMBER_WORDS.update({w: str(10 * i) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)})
FILLERS = {"uh", "um", "ah", "er", "eh", "mm", "hmm", "hm", "mhm", "uhhuh", "mmhmm"}   # keys of hesitation sounds (reported apart)


def key(text: str) -> str:
    """The comparison key of a word: lower case letters and digits only ("i'm" = "im", "11:15" = "1115"); a spelled-out
    number becomes its digits ("nine" = "9", "thirty" = "30"), because both transcripts mix the two spellings."""
    k = "".join(c for c in text.lower() if c.isalnum())
    return NUMBER_WORDS.get(k, k)


def split_compound(text: str) -> list:
    """A recognised token as the words the dataset would write: split at hyphens and slashes ("four-star" -> four, star;
    "bye-bye" -> bye, bye).  The parts share the token's times."""
    parts = [p for p in text.replace("/", "-").split("-") if clean(p)]
    return parts if len(parts) > 1 else [text]


def split_digits(words: list) -> list:
    """[(key, payload)] with every all-digit key split into single digits (payload repeated), so "561" and "5 6 1" compare
    equal: the dataset writes spelled-out numbers digit by digit, a recogniser may join them."""
    out = []
    for k, p in words:
        if len(k) > 1 and k.isdigit():
            out.extend((c, p) for c in k)
        else:
            out.append((k, p))
    return out


def align(ref: list, hyp: list, ref_t: list | None = None, hyp_t: list | None = None, gate_s: float | None = None) -> list:
    """Levenshtein alignment of two key sequences -> [(i | None, j | None)] in order: (i, j) = ref word i paired with hyp
    word j (equal keys = a match, else a substitution), (i, None) = deletion, (None, j) = insertion.  Among the alignments
    with the fewest edits the one with the most exact matches is taken.  With times (seconds) and gate_s, two words further
    apart than gate_s are never paired, so a repeated "yes" cannot be matched across turns."""
    n, m = len(ref), len(hyp)
    K = 1 << 20                                     # one edit; an exact match costs -1, so matches break ties between equal edit counts

    def step(i, j):                                 # cost of pairing ref[i] with hyp[j], None = not allowed
        if gate_s is not None and abs(ref_t[i] - hyp_t[j]) > gate_s:
            return None
        return -1 if ref[i] == hyp[j] else K

    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = i * K
    for j in range(1, m + 1):
        D[0][j] = j * K
    for i in range(1, n + 1):
        Di, Dp = D[i], D[i - 1]
        for j in range(1, m + 1):
            best = min(Dp[j], Di[j - 1]) + K
            c = step(i - 1, j - 1)
            if c is not None and Dp[j - 1] + c < best:
                best = Dp[j - 1] + c
            Di[j] = best
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        c = step(i - 1, j - 1) if i > 0 and j > 0 else None
        if c is not None and D[i][j] == D[i - 1][j - 1] + c:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i][j] == D[i - 1][j] + K:
            pairs.append((i - 1, None)); i -= 1
        else:
            pairs.append((None, j - 1)); j -= 1
    return pairs[::-1]


def turn_cuts(spans: list) -> list:
    """spans: [(turn_idx, start_s, end_s)] of one speaker's turns in time order -> the cut times between consecutive
    turns (the middle of each gap)."""
    return [(spans[i][2] + spans[i + 1][1]) / 2.0 for i in range(len(spans) - 1)]


def turn_of(t_s: float, spans: list, cuts: list) -> int:
    """The turn_idx a word at time t_s belongs to: the turn whose side of the gap middles it falls on."""
    return spans[bisect.bisect_right(cuts, t_s)][0]
