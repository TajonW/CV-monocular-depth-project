"""Refine depth near predicted semantic or instance boundaries."""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def label_boundaries(labels, classes=None):
    """Mark both endpoints of an adjacent, valid, different-label pair."""
    boundary = np.zeros(labels.shape, dtype=bool)
    for axis in (0, 1):
        z, marked = (np.moveaxis(a, axis, 0) for a in (labels, boundary))
        crosses = (z[:-1] >= 0) & (z[1:] >= 0) & (z[:-1] != z[1:])
        if classes is not None:
            semantic = np.moveaxis(classes, axis, 0)
            crosses &= (semantic[:-1] >= 0) & (semantic[:-1] == semantic[1:])
        marked[:-1] |= crosses
        marked[1:] |= crosses
    return boundary


def distance_from_boundary(boundary):
    return cv2.distanceTransform((~boundary).astype(np.uint8), cv2.DIST_C, 3)


def local_regions(depth, labels, weights, band_px, min_interior_px):
    distance = distance_from_boundary(label_boundaries(labels))
    update = (labels >= 0) & (weights > 0) & (distance <= band_px)
    interior = (labels >= 0) & (depth > 0) & (distance >= min_interior_px)
    return update, interior


def regional_candidates(depth, labels, update, interior, radius, min_samples):
    """Compute a same-label local median in memory-bounded blocks."""
    height, width = depth.shape
    rows, columns = np.nonzero(update)
    window = 2 * radius + 1

    def windows(values, fill):
        padded = np.pad(values, radius, mode="constant", constant_values=fill)
        return sliding_window_view(padded, (window, window))

    depths, tags, allowed = windows(depth, 0), windows(labels, -1), windows(interior, False)
    chosen_rows, chosen_columns, medians = [], [], []
    for start in range(0, len(rows), 1024):
        y, x = rows[start:start + 1024], columns[start:start + 1024]
        accept = (tags[y, x] == labels[y, x, None, None]) & allowed[y, x]
        count = accept.sum(axis=(1, 2))
        supported = count >= min_samples
        if not supported.any():
            continue
        chosen_rows.append(y[supported])
        chosen_columns.append(x[supported])
        values = np.where(accept, depths[y, x], np.inf)[supported].reshape(-1, window**2)
        values.sort(axis=1)
        n = count[supported]
        pos = np.arange(len(n))
        medians.append((values[pos, (n - 1) // 2] + values[pos, n // 2]) * 0.5)
    if not medians:
        return np.empty(0, np.intp), np.empty(0, np.intp), np.empty(0, np.float32)
    return np.concatenate(chosen_rows), np.concatenate(chosen_columns), np.concatenate(medians)


def refine(depth, weights, candidates, alpha):
    y, x, medians = candidates
    output = depth.copy()
    output[y, x] += (alpha * weights[y, x]) * (medians - output[y, x])
    return output
