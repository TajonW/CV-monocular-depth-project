"""Compress depth transitions using robust same-side depth estimates only."""

import cv2
import numpy as np

from .rgb_edge_agreement import gradient_ridges


def sample_depth(depth, y, x):
    """Bilinear samples with NaN at positions requiring invalid or out-of-bounds inputs."""
    h, w = depth.shape
    inside = (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
    y0 = np.clip(np.floor(y).astype(np.intp), 0, h - 1)
    x0 = np.clip(np.floor(x).astype(np.intp), 0, w - 1)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    a, b, c, d = depth[y0, x0], depth[y0, x1], depth[y1, x0], depth[y1, x1]
    fy, fx = y - y0.astype(np.float32), x - x0.astype(np.float32)
    valid = inside & (a > 0) & (b > 0) & (c > 0) & (d > 0)
    return np.where(valid, (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d), np.nan)


def cross_sections(depth, y, x, nx, ny, normal, tangent):
    normal, tangent = np.asarray(normal, np.float32), np.asarray(tangent, np.float32)
    y_grid = y[:, None] + ny[:, None] * normal + nx[:, None] * tangent
    x_grid = x[:, None] + nx[:, None] * normal - ny[:, None] * tangent
    return sample_depth(depth, y_grid, x_grid)


def anchor_samples(depth, band, ranges, coordinates):
    _, nx, ny, ridge = gradient_ridges(np.log(np.maximum(depth, 1e-6)), coordinates)
    positive = cv2.erode((depth > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    y, x = np.nonzero(ridge & band & positive)
    distances = np.arange(min(lo for lo, _ in ranges), max(hi for _, hi in ranges) + 1)
    tangent = np.tile([-1, 0, 1], len(distances))
    offsets = np.repeat(distances, 3)
    yy, xx = y.astype(np.float32), x.astype(np.float32)
    first = cross_sections(depth, yy, xx, nx[y, x], ny[y, x], -offsets, tangent)
    second = cross_sections(depth, yy, xx, nx[y, x], ny[y, x], offsets, tangent)
    return y, x, offsets, first, second


def quartiles(rows):
    count = np.count_nonzero(np.isfinite(rows), axis=1)
    sorted_rows = np.sort(rows, axis=1)
    pos = (count[:, None] - 1) * np.array([.25, .5, .75])
    below = np.floor(pos).astype(np.intp)
    above = np.ceil(pos).astype(np.intp)
    left = np.take_along_axis(sorted_rows, below, axis=1)
    right = np.take_along_axis(sorted_rows, above, axis=1)
    return (left + (pos - below) * (right - left)).astype(np.float32)


def supported_transition(raw, band, samples, sample_range, cfg):
    y, x, offsets, first, second = samples
    lo, hi = sample_range
    keep = (offsets >= lo) & (offsets <= hi)
    first, second = first[:, keep], second[:, keep]
    support = (np.isfinite(first).sum(axis=1) >= cfg["min_side_samples"])
    support &= np.isfinite(second).sum(axis=1) >= cfg["min_side_samples"]
    near, far = quartiles(first[support]), quartiles(second[support])
    gap = far[:, 1] - near[:, 1]
    stable = (far[:, 1] > cfg["min_side_jump_ratio"] * near[:, 1])
    stable &= np.maximum(near[:, 2] - near[:, 0], far[:, 2] - far[:, 0]) <= cfg["max_side_iqr_over_jump"] * gap
    y, x = y[support][stable], x[support][stable]
    near, gap = near[stable, 1], gap[stable]
    if not len(y):
        return (y, x), near, gap, near

    seeds = np.ones(raw.shape, np.uint8)
    seeds[y, x] = 0
    _, links = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    owner = np.full(int(links.max()) + 1, -1, np.intp)
    owner[links[y, x]] = np.arange(len(y))
    yy, xx = np.nonzero(band)
    anchor = owner[links[yy, xx]]
    if (anchor < 0).any():
        raise ValueError("Candidate pixel has no nearest anchor")
    within = (yy - y[anchor]) ** 2 + (xx - x[anchor]) ** 2 <= cfg["max_anchor_distance_px"] ** 2
    yy, xx, anchor = yy[within], xx[within], anchor[within]
    near, gap = near[anchor], gap[anchor]
    t = (raw[yy, xx] - near) / gap
    interior = (t > 0) & (t < 1)
    return (yy[interior], xx[interior]), near[interior], gap[interior], t[interior]


def sharpened_values(raw, weights, transition, gamma, alpha):
    pixels, near, gap, t = transition
    power = np.power(t, gamma)
    candidate = near + gap * power / (power + np.power(1 - t, gamma))
    return raw[pixels] + (alpha * weights[pixels]) * (candidate - raw[pixels])


PROFILE_COORDINATES = np.arange(-8, 9, dtype=np.float32)


def profile_metrics(lines, ratio):
    """Per-row midpoint and width of a stable, single rising 10–90% transition."""
    result = np.full((len(lines), 2), np.nan, np.float64)
    valid = np.isfinite(lines).all(axis=1) & (lines > 0).all(axis=1)
    ids = np.flatnonzero(valid)
    lines = lines[ids]
    near = np.median(lines[:, :4], axis=1)
    far = np.median(lines[:, -4:], axis=1)
    gap = far - near
    stable = far > ratio * near
    stable &= np.maximum(np.ptp(lines[:, :4], axis=1), np.ptp(lines[:, -4:], axis=1)) <= .5 * gap
    normalized = (lines[stable] - near[stable, None]) / gap[stable, None]
    crossings = []
    reliable = np.ones(len(normalized), bool)
    for value in (.1, .5, .9):
        rise = (normalized[:, :-1] <= value) & (normalized[:, 1:] > value)
        fall = (normalized[:, :-1] > value) & (normalized[:, 1:] <= value)
        col = np.argmax(rise, axis=1)
        row = np.arange(len(normalized))
        reliable &= (rise.sum(axis=1) == 1) & ~fall.any(axis=1)
        step = normalized[row, col + 1] - normalized[row, col]
        offset = np.divide(value - normalized[row, col], step, out=np.zeros_like(step), where=step != 0)
        crossings.append(PROFILE_COORDINATES[col] + offset)
    a, middle, b = crossings
    reliable &= (a <= middle) & (middle <= b) & (b - a > 0)
    result[ids[stable][reliable]] = np.column_stack((middle, b - a))[reliable]
    return result


def reference_profiles(truth, valid, ratio):
    """Choose reference lines exclusively from the filled GT and the course crop."""
    clean = np.where(valid, truth, np.nan).astype(np.float32)
    safe = np.where(valid, truth, 1.).astype(np.float32)
    coords = np.indices(safe.shape, dtype=np.float32)
    magnitude, nx, ny, ridges = gradient_ridges(np.log(safe), coords)
    y, x = np.nonzero(ridges & valid)
    if not len(y):
        return tuple(np.empty(0, np.float32) for _ in range(4)), np.empty((0, 2))
    normals = (nx[y, x], ny[y, x])
    y, x = y.astype(np.float32), x.astype(np.float32)
    stats = profile_metrics(cross_sections(clean, y, x, *normals, PROFILE_COORDINATES, 0), ratio)
    useful = np.isfinite(stats[:, 0]) & (np.abs(stats[:, 0]) <= 2.5)
    y, x, score = y[useful], x[useful], magnitude[y[useful].astype(int), x[useful].astype(int)]
    # Limit influence of long contours: strongest eligible ridge per 8×8 tile.
    tile = y.astype(int) // 8 * ((truth.shape[1] + 7) // 8) + x.astype(int) // 8
    order = np.argsort(-score, kind="stable")
    _, first = np.unique(tile[order], return_index=True)
    ids = order[np.sort(first)[:200]]
    return (y[ids], x[ids], normals[0][useful][ids], normals[1][useful][ids]), stats[useful][ids]
