"""Multi-channel guided filtering with explicit Lab chroma scaling."""

import cv2
import numpy as np

from .rgb_edge_agreement import depth_jumps


def rgb_to_lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)


def box_mean(values, radius):
    size = (2 * radius + 1,) * 2
    return cv2.boxFilter(values, -1, size, borderType=cv2.BORDER_REFLECT_101)


class ColorGuidance:
    def __init__(self, guide, depth, radius):
        self.guide = guide
        self.radius = radius
        self.mean_depth = box_mean(depth, radius)
        self.mean_guide = box_mean(guide, radius)
        self.cov_depth = box_mean(guide * depth[..., None], radius) - self.mean_guide * self.mean_depth[..., None]
        self.covariance = np.empty((*depth.shape, 3, 3), dtype=np.float32)
        for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)):
            product = box_mean(guide[..., i] * guide[..., j], radius)
            cov = product - self.mean_guide[..., i] * self.mean_guide[..., j]
            if i == j:
                np.maximum(cov, 0, out=cov)
            self.covariance[..., i, j] = self.covariance[..., j, i] = cov

    def filter(self, epsilon, beta):
        # For beta > 0, solve in the original Lab coordinates with the
        # equivalent chroma regularization eps/beta**2. This reuses covariance
        # over the entire development grid without changing the objective.
        cov = self.covariance.copy()
        rhs = self.cov_depth
        cov[..., 0, 0] += epsilon
        if beta == 0:
            cov[..., 0, 1:] = cov[..., 1:, 0] = 0
            cov[..., 1:, 1:] = np.eye(2, dtype=np.float32)
            rhs = rhs.copy()
            rhs[..., 1:] = 0
        else:
            cov[..., 1, 1] += epsilon / beta**2
            cov[..., 2, 2] += epsilon / beta**2
        slopes = np.linalg.solve(cov, rhs[..., None])[..., 0]
        intercept = self.mean_depth - np.sum(slopes * self.mean_guide, axis=-1)
        return np.sum(box_mean(slopes, self.radius) * self.guide, axis=-1) + box_mean(intercept, self.radius)


def color_texture_pairs(lab, truth, valid, raw, update_band, cfg):
    """Eligible flat-truth pairs inside the shared update support."""
    kernel = np.ones((3, 3), np.uint8)
    safe = np.where(valid, truth, 0).astype(np.float32)
    minimum, maximum = cv2.erode(safe, kernel), cv2.dilate(safe, kernel)
    flat = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    flat &= maximum < (1 + cfg["flat_truth_relative_range"]) * minimum
    original = depth_jumps(raw, cfg["depth_jump_ratio"])
    pairs = []
    for axis, jumped in enumerate(original, 1):
        # depth_jumps enumerates columns first, then rows.
        before = (slice(None), slice(None, -1)) if axis == 1 else (slice(None, -1), slice(None))
        after = (slice(None), slice(1, None)) if axis == 1 else (slice(1, None), slice(None))
        ab0, ab1 = lab[before][..., 1:], lab[after][..., 1:]
        chroma = np.hypot(ab0[..., 0] - ab1[..., 0], ab0[..., 1] - ab1[..., 1])
        pairs.append(flat[before] & flat[after] & ~jumped & (update_band[before] | update_band[after])
                     & (chroma >= cfg["min_texture_chroma_difference"]))
    return tuple(pairs)
