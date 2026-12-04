"""Extend short, partly detected foreground strips along grayscale contours."""

from dataclasses import dataclass

import cv2
import numpy as np

from .narrow_depth_edges import narrow_pairs, signed_jumps


@dataclass
class Proposal:
    depth: np.ndarray
    distance: np.ndarray

    def add_strip(self, row, left, right, depth, distance):
        region = np.s_[row, left + 1:right + 1]
        nearer = self.distance[region] > distance
        self.depth[region][nearer] = depth
        self.distance[region][nearer] = distance

    @property
    def transpose(self):
        return Proposal(self.depth.T, self.distance.T)

    def apply(self, local, length, alpha):
        selected = self.distance <= length
        completed = local.copy()
        completed[selected] += alpha * (self.depth[selected] - local[selected])
        return completed, selected


def grayscale_jumps(gray, threshold):
    """Return signed ridges at the same between-pixel coordinates as depth jumps."""
    smoothed = cv2.blur(gray, (1, 3), borderType=cv2.BORDER_REFLECT_101)
    dx = np.diff(smoothed, axis=1)
    magnitude = np.abs(dx)
    ridge = magnitude >= threshold
    ridge[:, 1:] &= magnitude[:, 1:] >= magnitude[:, :-1]
    ridge[:, :-1] &= magnitude[:, :-1] > magnitude[:, 1:]
    return np.where(ridge, np.sign(dx), 0).astype(np.int8)


def nearest(row, position, direction, tolerance):
    """Find an unambiguous nearest edge of the requested orientation."""
    hits = [position + dx for dx in range(-tolerance, tolerance + 1)
            if 0 <= position + dx < row.size and row[position + dx] == direction]
    if not hits:
        return None
    hits.sort(key=lambda x: abs(x - position))
    if len(hits) > 1 and abs(hits[0] - position) == abs(hits[1] - position):
        return None
    return hits[0]


def background(row, left, right, max_ratio):
    """Estimate local background slightly outside each edge."""
    if left < 3 or right + 5 > row.size:
        return None
    before = float(np.median(row[left - 3:left]))
    after = float(np.median(row[right + 2:right + 5]))
    lo, hi = min(before, after), max(before, after)
    if not np.isfinite(lo + hi) or lo <= 0 or hi > lo * max_ratio:
        return None
    return (before + after) / 2


def trace(raw, rgb_edges, depth_edges, anchor, cfg, single, paired):
    y, left, right = anchor
    tolerance = cfg["match_tolerance_px"]
    low, high = cfg["min_width_px"], cfg["max_width_px"]
    max_change = cfg["max_width_change_px"]
    max_ratio = cfg["max_background_ratio"]
    origin = raw[y]
    base = background(origin, left, right, max_ratio)
    if base is None:
        return
    foreground_ratio = float(np.median(origin[left + 1:right + 1])) / base
    if not 0 < foreground_ratio < 1 / cfg["depth_jump_ratio"]:
        return

    rgb_row = rgb_edges[y]
    polarity_options = []
    for sign in (-1, 1):
        a = nearest(rgb_row, left, sign, tolerance)
        b = nearest(rgb_row, right, -sign, tolerance)
        if a is not None and b is not None and low <= b - a <= high:
            polarity_options.append((abs(a - left) + abs(b - right), a, b, sign))
    polarity_options.sort()
    if not polarity_options or (len(polarity_options) == 2 and polarity_options[0][0] == polarity_options[1][0]):
        return
    _, start_left, start_right, sign = polarity_options[0]
    width = start_right - start_left

    for direction in (-1, 1):
        a, b = start_left, start_right
        for distance in range(1, max(cfg["max_length_px"]) + 1):
            row = y + direction * distance
            if not 0 <= row < raw.shape[0]:
                break
            next_a = nearest(rgb_edges[row], a, sign, tolerance)
            next_b = nearest(rgb_edges[row], b, -sign, tolerance)
            if next_a is None or next_b is None:
                break
            a, b = next_a, next_b
            if not low <= b - a <= high or abs(b - a - width) > max_change:
                break
            # Distinct depth jumps must match the left and right areas independently.
            left_depth = nearest(depth_edges[row], a, -1, tolerance)
            right_depth = nearest(depth_edges[row], b, 1, tolerance)
            if left_depth is None and right_depth is None:
                break
            if left_depth is not None and right_depth is not None:
                if left_depth >= right_depth:
                    break
                continue
            base = background(raw[row], a, b, max_ratio)
            if base is None:
                break
            if left_depth is not None:
                aa, bb = a, a + width
            else:
                aa, bb = b - width, b
            if aa < 0 or bb >= depth_edges.shape[1]:
                break
            target = base * foreground_ratio
            paired.add_strip(row, a, b, target, distance)
            single.add_strip(row, aa, bb, target, distance)


def proposals(raw, gray, cfg):
    """Return single-side and two-side placement on the same accepted short segments."""
    sentinel = max(cfg["max_length_px"]) + 1
    single = Proposal(np.zeros_like(raw), np.full(raw.shape, sentinel, dtype=np.uint8))
    paired = Proposal(np.zeros_like(raw), np.full(raw.shape, sentinel, dtype=np.uint8))
    for depth, image, control, method in ((raw, gray, single, paired),
                                          (raw.T, gray.T, single.transpose, paired.transpose)):
        valid = np.isfinite(depth) & (depth > 0)
        ratio = cfg["depth_jump_ratio"]
        anchors = narrow_pairs(depth, valid, ratio, cfg["min_width_px"], cfg["max_width_px"])
        y, a, b, sign = anchors
        foreground = sign < 0
        if not foreground.any():
            continue
        rgb_edges = grayscale_jumps(image, cfg["min_rgb_jump"])
        depth_edges = signed_jumps(np.where(valid, depth, 0), ratio)
        depth_edges[~(valid[:, :-1] & valid[:, 1:])] = 0
        for anchor in zip(y[foreground], a[foreground], b[foreground], strict=True):
            trace(depth, rgb_edges, depth_edges, anchor, cfg, control, method)
    return single, paired
