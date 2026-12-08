"""Replace constant same-side depth estimates with robust inverse-depth planes."""

import cv2
import numpy as np

from .depth_sharpening import cross_sections, quartiles, reference_profiles, sample_depth
from .rgb_edge_agreement import gradient_ridges


def fit_inverse_plane(samples, normal, tangent, min_samples):
    """Fit 1/z in local coordinates, trim up to two high residuals, then refit."""
    n_center = float(np.mean(normal))
    x = np.column_stack((normal - n_center, tangent, np.ones_like(normal))).astype(np.float64)
    gram = (x[:, :, None] * x[:, None, :]).reshape(len(x), 9)
    valid = np.isfinite(samples) & (samples > 0)
    q = np.divide(1., samples, out=np.zeros(samples.shape, np.float64), where=valid)

    def least_squares(use):
        matrix = (use @ gram).reshape(-1, 3, 3)
        rhs = (q * use) @ x
        good = (use.sum(axis=1) >= min_samples) & (np.linalg.det(matrix) > 1e-8)
        coefficients = np.full((len(samples), 3), np.nan, np.float64)
        coefficients[good] = np.linalg.solve(matrix[good], rhs[good, :, None])[..., 0]
        return coefficients

    def residuals(coefficients):
        estimate = coefficients @ x.T
        ratio = np.divide(q, estimate, out=np.full_like(estimate, np.inf), where=estimate > 0)
        return np.abs(ratio - 1)

    first = least_squares(valid)
    residual = np.where(valid, residuals(first), -1.)
    trim_count = np.maximum(np.minimum(valid.sum(axis=1) - min_samples, 2), 0)
    largest = np.argsort(-residual, axis=1, kind="stable")[:, :2]
    use = valid.copy()
    y, k = np.nonzero(np.arange(2)[None, :] < trim_count[:, None])
    use[y, largest[y, k]] = False
    refit = least_squares(use)
    coefficients = np.where(np.isfinite(refit), refit, first)
    residual = np.sort(np.where(valid, residuals(coefficients), np.inf), axis=1)
    count = valid.sum(axis=1)
    ids = np.arange(len(samples))
    median = .5 * (residual[ids, np.maximum(count - 1, 0) // 2] + residual[ids, count // 2])
    coefficients[:, 2] -= n_center * coefficients[:, 0]
    return coefficients.astype(np.float32), median.astype(np.float32)


def value_of_plane(coefficients, normal, tangent):
    q = coefficients[..., 0] * normal + coefficients[..., 1] * tangent + coefficients[..., 2]
    return np.divide(1., q, out=np.full_like(q, np.nan), where=q > 0)


def sampling_offsets(sample_range):
    samples = np.arange(sample_range[0], sample_range[1] + 1, dtype=np.float32)
    return np.repeat(samples, 3), np.tile(np.array([-1, 0, 1], np.float32), len(samples))


def median_support(raw, band, sample_range, coordinates, cfg):
    """Recover the frozen median arm's anchors, samples and pixel assignments."""
    _, nx, ny, ridge = gradient_ridges(np.log(np.maximum(raw, 1e-6)), coordinates)
    positive = cv2.erode((raw > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    y, x = np.nonzero(ridge & band & positive)
    offset, tangential = sampling_offsets(sample_range)
    yy, xx = y.astype(np.float32), x.astype(np.float32)
    ux, uy = nx[y, x], ny[y, x]
    left = cross_sections(raw, yy, xx, ux, uy, -offset, tangential)
    right = cross_sections(raw, yy, xx, ux, uy, offset, tangential)
    enough = (np.isfinite(left).sum(axis=1) >= cfg["min_side_samples"]) & (np.isfinite(right).sum(axis=1) >= cfg["min_side_samples"])
    near, far = quartiles(left[enough]), quartiles(right[enough])
    gap = far[:, 1] - near[:, 1]
    stable = (far[:, 1] > cfg["min_side_jump_ratio"] * near[:, 1])
    stable &= np.maximum(near[:, 2] - near[:, 0], far[:, 2] - far[:, 0]) <= cfg["max_side_iqr_over_jump"] * gap
    retained = np.flatnonzero(enough)[stable]
    y, x = y[retained], x[retained]
    near, gap = near[stable, 1], gap[stable]
    if not len(y):
        return ((y, x), near, gap, near), (left[retained], right[retained]), (y, near, near)
    seeds = np.ones(raw.shape, np.uint8)
    seeds[y, x] = 0
    _, labels = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    owner = np.full(int(labels.max()) + 1, -1, np.intp)
    owner[labels[y, x]] = np.arange(len(y))
    yy, xx = np.nonzero(band)
    ids = owner[labels[yy, xx]]
    if np.any(ids < 0):
        raise ValueError("A median-band pixel has no assigned anchor")
    dy, dx = yy - y[ids], xx - x[ids]
    within = dx**2 + dy**2 <= cfg["max_anchor_distance_px"] ** 2
    yy, xx, ids, dx, dy = yy[within], xx[within], ids[within], dx[within].astype(np.float32), dy[within].astype(np.float32)
    near_pixel, gap_pixel = near[ids], gap[ids]
    t = (raw[yy, xx] - near_pixel) / gap_pixel
    interior = (t > 0) & (t < 1)
    ux, uy = ux[retained][ids], uy[retained][ids]
    normal, tangent = dx * ux + dy * uy, -dx * uy + dy * ux
    transition = (yy[interior], xx[interior]), near_pixel[interior], gap_pixel[interior], t[interior]
    return transition, (left[retained], right[retained]), (ids[interior], normal[interior], tangent[interior])


def plane_support(raw, median, samples, assignment, sample_range, cfg):
    offset, tangent = sampling_offsets(sample_range)
    first, e_first = fit_inverse_plane(samples[0], -offset, tangent, cfg["min_side_samples"])
    second, e_second = fit_inverse_plane(samples[1], offset, tangent, cfg["min_side_samples"])
    anchor, normal, tangent = assignment
    near = value_of_plane(first[anchor], normal, tangent)
    far = value_of_plane(second[anchor], normal, tangent)
    residual = np.maximum(e_first[anchor], e_second[anchor])
    gap = far - near
    t = np.divide(raw[median[0]] - near, gap, out=np.zeros_like(gap), where=gap > 0)
    valid = (far > cfg["min_side_jump_ratio"] * near) & (t > 0) & (t < 1) & np.isfinite(residual)
    return near, gap, t, np.where(valid, residual, np.inf)


def sloped_truth_samples(truth, valid, sample_range, residual_limit, min_variation):
    """Classify GT sides with separate support strips, score at inner 1–3 px."""
    positions, _ = reference_profiles(truth, valid, 1.10)
    y, x, nx, ny = positions
    samples = np.where(valid, truth, np.nan).astype(np.float32)
    offset, tangent = sampling_offsets(sample_range)
    sides = []
    for direction in (-1, 1):
        normal = direction * offset
        q = cross_sections(samples, y, x, nx, ny, normal, tangent)
        coefficients, residuals = fit_inverse_plane(q, normal, tangent, min_samples=5)
        fitted = value_of_plane(coefficients[:, None, :], normal[None, :], tangent[None, :])
        minimum = fitted.min(axis=1)
        eligible = (residuals <= residual_limit) & (fitted.max(axis=1) > (1 + min_variation) * minimum)
        target = direction * np.arange(1, 4, dtype=np.float32)
        y_sample = y[eligible, None] + ny[eligible, None] * target
        x_sample = x[eligible, None] + nx[eligible, None] * target
        sides.append((y_sample.ravel(), x_sample.ravel()))
    ys, xs = (np.concatenate(v) for v in zip(*sides, strict=True))
    depths = sample_depth(samples, ys, xs)
    good = np.isfinite(depths)
    return ys[good], xs[good], depths[good]
