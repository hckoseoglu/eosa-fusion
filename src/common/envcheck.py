"""Guard against an environment that computes wrong numbers silently.  src.common imports it, so every experiment,
training and evaluation entry point runs the check before touching data.

numpy < 2.3.1 on Python 3.14 evaluates `a - x` (and the other binary operators) IN PLACE when `a` is a function-local
array above numpy's 256 KiB temporary-elision threshold: Python 3.14 keeps borrowed references on its evaluation stack,
so numpy sees a reference count of 1 and reuses the operand as the output.  Found 8 Nov 2026 in
src.common.metrics.bootstrap_matched (every target after the first was matched on an array already shifted by the
previous target).  The cluster (Python 3.10, numpy < 2) is not affected; moshi 0.2.13 declares numpy < 2.3 but runs with
2.5.4 (tested 8 Nov 2026: imports, Mimi, the metric sweep).
"""
import sys

import numpy as np


def elision_mutates_locals() -> bool:
    a = np.zeros(65536, dtype=np.float64)   # 512 KiB: above the elision threshold
    _ = a - 1.0
    return bool(a[0] != 0.0)


def check():
    if elision_mutates_locals():
        raise ImportError(
            f"numpy {np.__version__} on Python {sys.version.split()[0]} modifies function-local arrays in place "
            "(temporary-elision bug, Python 3.14 + numpy < 2.3.1): numpy results would be silently wrong.  "
            "Fix: pip install -U 'numpy>=2.3.1'  (moshi's numpy<2.3 pin can be ignored).  See src/common/envcheck.py.")
