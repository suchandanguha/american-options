"""Shared type aliases and helpers."""

from __future__ import annotations

from typing import Literal

import numpy as np

OptionKind = Literal["call", "put"]


def payoff(spot: np.ndarray | float, strike: float, kind: OptionKind) -> np.ndarray:
    """Intrinsic value ``max(S - K, 0)`` for a call or ``max(K - S, 0)`` for a put."""
    spot = np.asarray(spot, dtype=float)
    if kind == "call":
        return np.maximum(spot - strike, 0.0)
    if kind == "put":
        return np.maximum(strike - spot, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
