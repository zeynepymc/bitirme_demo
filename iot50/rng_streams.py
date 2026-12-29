"""Keyed, order-independent random stream factory (no global RNG, no built-in hash())."""
from __future__ import annotations

import numpy as np

# Immutable stream IDs
NET_POS = 1
NET_WAKE = 2
NET_LINK_LOSS = 3
NET_LINK_DELAY = 4
MODEL_INIT = 5
MASK_INIT = 6
TRAIN = 10
NOISE = 11
ATTACK = 20
SELECT = 30
FILTER = 40
DATA = 50
ALARM = 70


def rng(root: int, stream: int, a: int = 0, b: int = 0, c: int = 0) -> np.random.Generator:
    """Return an isolated NumPy Generator keyed by exactly 5 integers."""
    ss = np.random.SeedSequence([int(root), int(stream), int(a), int(b), int(c)])
    return np.random.default_rng(ss)
