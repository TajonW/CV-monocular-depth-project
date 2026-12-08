"""Grayscale-guided local refinement of raw metric depth."""

import cv2
import numpy as np


def guided_filter(guide, depth, radius, epsilon):
    """Scalar guided filter (He et al.), with reflected borders."""
    size = (2 * radius + 1,) * 2

    def mean(values):
        return cv2.boxFilter(values, -1, size, borderType=cv2.BORDER_REFLECT_101)

    mean_guide, mean_depth = mean(guide), mean(depth)
    variance = np.maximum(mean(guide * guide) - mean_guide**2, 0)
    covariance = mean(guide * depth) - mean_guide * mean_depth
    slope = covariance / (variance + epsilon)
    intercept = mean_depth - slope * mean_guide
    return mean(slope) * guide + mean(intercept)


def prediction_boundary_weights(depth, stride, jump, expansion):
    """Mark each qualifying segment, then taper in Chebyshev distance."""
    h, w = depth.shape
    seeds = np.zeros(depth.shape, dtype=bool)
    for axis in (0, 1):
        oriented = depth if axis == 0 else depth.T
        marked = seeds if axis == 0 else seeds.T
        first, last = oriented[:-stride], oriented[stride:]
        # Skip nonpositive pairs; the original predictions still count in evaluation.
        minimum = np.minimum(first, last)
        hits = (minimum > 0) & (np.abs(last - first) > jump * minimum)
        for offset in range(stride + 1):
            marked[offset:oriented.shape[0] - stride + offset] |= hits
    if not seeds.any():
        return np.zeros((h, w), dtype=np.float32)
    distance = cv2.distanceTransform((~seeds).astype(np.uint8), cv2.DIST_C, 3)
    return np.maximum(1 - distance / (expansion + 1), 0)


def mix(depth, candidate, alpha, weight):
    return depth + (alpha * weight) * (candidate - depth)


def truth_boundary_band(truth, valid, ratio, expansion):
    """Use only valid GT endpoint pairs, then intersect the dilated band with GT validity."""
    edges = np.zeros(truth.shape, dtype=bool)
    for axis in (0, 1):
        z, mask = (truth, valid) if axis == 0 else (truth.T, valid.T)
        marked = edges if axis == 0 else edges.T
        first, last = z[:-1], z[1:]
        transition = mask[:-1] & mask[1:] & (np.maximum(first, last) > ratio * np.minimum(first, last))
        marked[:-1] |= transition
        marked[1:] |= transition
    size = 2 * expansion + 1
    return cv2.dilate(edges.astype(np.uint8), np.ones((size, size), dtype=np.uint8)).astype(bool) & valid
