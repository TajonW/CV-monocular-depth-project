"""Measure the benefit of a frozen update and distribute a fixed update budget."""

import cv2
import numpy as np

from src.metric.metrics import MAX_DEPTH, MIN_DEPTH
from .uncertainty_refinement import uncertainty_rank

FEATURE_NAMES = ('log_depth', 'relative_update', 'boundary_weight', 'gray_gradient',
                 'log_depth_gradient', 'gradient_alignment', 'gray_gradient_mean_9x9')


def gradient(image):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, scale=1 / 8)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, scale=1 / 8)
    return gx, gy, np.hypot(gx, gy)


def gate_features(raw, local, gray, boundary_weight, crop, active, rgb_gradient):
    log_depth = np.log(np.maximum(raw, np.float32(MIN_DEPTH)))
    dx, dy, depth_mag = gradient(log_depth)
    gx, gy, gray_mag = rgb_gradient
    normalizer = gray_mag * depth_mag
    alignment = np.divide(np.abs(gx * dx + gy * dy), normalizer,
                          out=np.zeros_like(normalizer), where=normalizer > 1e-8)
    texture = cv2.boxFilter(gray_mag, -1, (9, 9), normalize=True)
    maps = (log_depth, (local - raw) / np.maximum(raw, np.float32(MIN_DEPTH)), boundary_weight,
            gray_mag, depth_mag, np.minimum(alignment, 1.0), texture)
    return np.column_stack([value[crop][active] for value in maps])


def gains(raw, local, truth):
    original = np.clip(raw.astype(np.float64), MIN_DEPTH, MAX_DEPTH)
    refined = np.clip(local.astype(np.float64), MIN_DEPTH, MAX_DEPTH)
    return (np.abs(original - truth) - np.abs(refined - truth)) / truth


def budget_weights(scores, delta, fraction, ramp):
    """Use a common rank ramp and solve its per-image threshold for the target L1 update."""
    if not scores.size:
        return np.empty(0, dtype=np.float32)
    rank, informative = uncertainty_rank(scores)
    mass = np.abs(delta).astype(np.float64)
    total = mass.sum()
    if not informative or total == 0:
        return np.full(scores.shape, fraction, dtype=np.float32)
    target = fraction * total
    lo, hi = -ramp, 1.0
    for _ in range(22):
        center = (lo + hi) / 2
        weight = np.clip((rank - center) / ramp, 0, 1)
        if np.sum(mass * weight) > target:
            lo = center
        else:
            hi = center
    return np.clip((rank - (lo + hi) / 2) / ramp, 0, 1)


def apply_weights(raw, crop, active, delta, weights):
    depth = raw.copy()
    original = raw[crop][active]
    depth[crop][active] = original + weights * delta
    mass = float(np.abs(depth[crop][active] - original).sum(dtype=np.float64))
    return depth, mass


def synthetic_checks():
    np.testing.assert_allclose(gains(np.array([2.4, 2.2, 2.0]), np.array([2.2, 2.4, 2.0]), 2.0),
                               [0.10, -0.10, 0])
    scores, delta = np.array([3., 1., 1., 2.]), np.array([0.25, 0.10, -0.40, 0.7])
    weights = budget_weights(scores, delta, .5, .1)
    np.testing.assert_allclose(np.sum(np.abs(delta) * weights), .5 * np.abs(delta).sum(), atol=2e-6)
    assert weights[0] >= weights[3] >= weights[1] == weights[2]
    np.testing.assert_array_equal(budget_weights(np.ones(4), delta, .5, .1), np.full(4, .5))
    assert budget_weights(np.empty(0), np.empty(0), .5, .1).size == 0
    raw = np.full((2, 3), 2, dtype=np.float32)
    crop = np.s_[0:2, 1:3]
    active = np.array([[True, False], [True, False]])
    depth, mass = apply_weights(raw, crop, active, np.array([.25, -.5]), np.array([.5, .5]))
    np.testing.assert_array_equal(depth, [[2, 2.125, 2], [2, 1.75, 2]])
    assert mass == .375
    return dict(status='passed', signed_gains=True, equal_mass_with_signed_nonuniform_changes=True,
                tied_ranks_share_weights=True, flat_and_empty_supported=True, active_only=True)
