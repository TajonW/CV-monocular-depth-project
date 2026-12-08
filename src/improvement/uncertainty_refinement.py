"""Rank UniDepthV2 error estimates and distribute a frozen RGB update."""

import numpy as np


def uncertainty_rank(values):
    """Within-image empirical mid-ranks; equal error estimates receive equal ranks."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = ((counts.cumsum() - .5 * counts) / len(values)).astype(np.float32)
    return ranks[inverse], len(counts) > 1


def rank_gate(rank, fraction, ramp, informative):
    """Soften the lower edge of the high-ranked update region."""
    if not informative:
        return np.full(rank.shape, fraction, np.float32)
    return np.clip((rank - np.float32(1 - fraction)) / np.float32(ramp), 0, 1)


def controlled_updates(raw, local, band, rank, informative, fraction, ramp):
    original, delta = raw[band], local[band] - raw[band]
    weight = rank_gate(rank, fraction, ramp, informative)
    selected = raw.copy()
    selected[band] = original + weight * delta
    target = float(np.abs(selected[band] - original).sum(dtype=np.float64))
    available = float(np.abs(delta).sum(dtype=np.float64))
    scale = target / available if available else 0.0
    uniform = raw.copy()
    uniform[band] = original + np.float32(scale) * delta
    actual = float(np.abs(uniform[band] - original).sum(dtype=np.float64))
    return selected, uniform, weight, scale, abs(target - actual)
