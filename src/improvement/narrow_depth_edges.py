"""Evaluate opposite depth jumps around narrow structures on rows and columns."""

import numpy as np


def signed_jumps(depth, ratio):
    left, right = depth[:, :-1], depth[:, 1:]
    jumps = np.maximum(left, right) > ratio * np.minimum(left, right)
    return np.where(jumps, np.sign(right-left), 0).astype(np.int8)


def narrow_pairs(truth, valid, ratio, min_gap, max_gap):
    """Nearest opposite jump 3–10 px away with comparable outside depths."""
    safe = np.where(valid, truth, 0)
    signs = signed_jumps(safe, ratio)
    signs[~(valid[:, :-1] & valid[:, 1:])] = 0
    h, w = signs.shape
    candidates = np.where(signs != 0, np.arange(w), w)
    nearest = np.minimum.accumulate(candidates[:, ::-1], axis=1)[:, ::-1]
    y, first = np.nonzero(signs[:, :-1])
    second = nearest[y, first+1]
    gap = second-first
    good = (second < w) & (gap >= min_gap) & (gap <= max_gap)
    y, first, second = y[good], first[good], second[good]
    first_sign, second_sign = signs[y, first], signs[y, second]
    left, right = safe[y, first], safe[y, second+1]
    # All samples between the two outside pixels must have valid GT.
    invalid = np.pad(np.cumsum(~valid, axis=1), ((0, 0), (1, 0)))
    enclosed = invalid[y, second+2] == invalid[y, first]
    good = ((first_sign == -second_sign) & enclosed
            & (np.maximum(left, right) <= ratio*np.minimum(left, right)))
    return y[good], first[good], second[good], first_sign[good]


def preserved_pairs(depth, valid, pairs, ratio, tolerance):
    y, first, second, signs = pairs
    jumps = signed_jumps(depth, ratio)
    jumps[~(valid[:, :-1] & valid[:, 1:])] = 0
    offset = np.arange(-tolerance, tolerance+1)
    a, b = first[:, None]+offset, second[:, None]+offset
    limit = jumps.shape[1]

    def matching(positions, direction):
        return ((positions >= 0) & (positions < limit)
                & (jumps[y[:, None], positions.clip(0, limit-1)] == direction[:, None]))

    a_found, b_found = matching(a, signs), matching(b, -signs)
    leftmost = np.min(np.where(a_found, a, limit), axis=1)
    rightmost = np.max(np.where(b_found, b, -1), axis=1)
    return int(np.count_nonzero(leftmost < rightmost))


def pair_coverage(gate, pairs):
    y, first, second, _ = pairs
    a = gate[y, first] | gate[y, first+1]
    b = gate[y, second] | gate[y, second+1]
    return int(a.sum()+b.sum()), int((a & b).sum())
