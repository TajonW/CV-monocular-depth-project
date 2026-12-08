"""Blend the two frozen refinements at supported object boundaries."""

import numpy as np


def instance_gate(labels, candidates, relative_jump, width, thing_id_start):
    """Accept only supported adjacent pairs and extend within each region."""
    y, x, values = candidates
    medians = np.zeros(labels.shape, np.float32)
    medians[y, x] = values
    seed = np.zeros(labels.shape, dtype=bool)
    accepted_pairs = 0
    for axis in (0, 1):
        z = np.moveaxis(labels, axis, 0)
        d = np.moveaxis(medians, axis, 0)
        hit = (z[:-1] >= 0) & (z[1:] >= 0) & (z[:-1] != z[1:])
        hit &= (z[:-1] >= thing_id_start) | (z[1:] >= thing_id_start)
        hit &= (d[:-1] > 0) & (d[1:] > 0)
        hit &= np.abs(d[1:] - d[:-1]) > relative_jump * np.minimum(d[1:], d[:-1])
        ends = np.moveaxis(seed, axis, 0)
        ends[:-1] |= hit
        ends[1:] |= hit
        accepted_pairs += int(hit.sum())

    gate = seed.astype(np.float32)
    if not accepted_pairs:
        return gate, accepted_pairs
    # Grow one pixel per step, staying within the source region ID.
    h, w = labels.shape
    frontier = seed
    for distance in range(1, width + 1):
        neighbors = np.zeros_like(seed)
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            target = np.s_[max(0, dy):min(h, h + dy), max(0, dx):min(w, w + dx)]
            source = np.s_[max(0, -dy):min(h, h - dy), max(0, -dx):min(w, w - dx)]
            neighbors[target] |= frontier[source] & (labels[source] == labels[target])
        frontier = neighbors & (gate == 0)
        gate[frontier] = 1 - distance / (width + 1)
    gate[medians == 0] = 0
    return gate, accepted_pairs


def blend(rgb_depth, instance_depth, gate, beta):
    if beta == 0:
        return rgb_depth
    return rgb_depth + (beta * gate) * (instance_depth - rgb_depth)
