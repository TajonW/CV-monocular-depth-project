"""Select RGB-guided updates near spatially and directionally matching edges."""

from itertools import product

import cv2
import numpy as np


def gradient_ridges(image, coordinates):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    magnitude = np.hypot(gx, gy)
    divisor = np.maximum(magnitude, np.finfo(np.float32).tiny)
    nx, ny = gx / divisor, gy / divisor
    y, x = coordinates
    forward = cv2.remap(magnitude, x + nx, y + ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    backward = cv2.remap(magnitude, x - nx, y - ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    ridges = (magnitude > 0) & (magnitude >= forward) & (magnitude >= backward)
    ridges &= (magnitude > forward) | (magnitude > backward)
    return magnitude, nx, ny, ridges


def match_edges(gray, depth, band, radii, percentile, coordinates):
    """Return the largest unsigned gradient-normal dot product per anchor and radius."""
    depth_valid = depth > 0
    log_depth = np.log(np.maximum(depth, 1e-6))
    _, dx, dy, depth_ridges = gradient_ridges(log_depth, coordinates)
    mag, ix, iy, rgb_ridges = gradient_ridges(gray, coordinates)
    depth_ridges &= band & (cv2.erode(depth_valid.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0)
    threshold = float(np.percentile(mag[band], percentile)) if band.any() else np.inf
    rgb_ridges &= band & (mag >= threshold)
    yy, xx = np.nonzero(depth_ridges)
    dx, dy = dx[yy, xx], dy[yy, xx]
    h, w = depth.shape
    best = np.full(len(yy), -1, np.float32)
    scores = {}
    previous = -1
    for radius in sorted(set(radii)):
        for oy, ox in product(range(-radius, radius + 1), repeat=2):
            if not previous < ox * ox + oy * oy <= radius * radius:
                continue
            yq, xq = yy + oy, xx + ox
            inside = (yq >= 0) & (yq < h) & (xq >= 0) & (xq < w)
            ids = np.flatnonzero(inside)
            ids = ids[rgb_ridges[yq[ids], xq[ids]]]
            qy, qx = yq[ids], xq[ids]
            cosine = np.abs(dx[ids] * ix[qy, qx] + dy[ids] * iy[qy, qx])
            best[ids] = np.maximum(best[ids], cosine)
        scores[radius] = best.copy()
        previous = radius * radius
    return (yy, xx), scores, rgb_ridges, mag


def update_gate(band, anchors, scores, expansion, angle_deg=None):
    threshold = 0.0 if angle_deg is None else np.cos(np.deg2rad(angle_deg))
    accepted = scores >= threshold
    seeds = np.zeros(band.shape, np.uint8)
    y, x = anchors
    seeds[y[accepted], x[accepted]] = 1
    kernel = np.ones((2 * expansion + 1, 2 * expansion + 1), np.uint8)
    gate = band & (cv2.dilate(seeds, kernel) != 0)
    return gate, int(accepted.sum())


def matched_strength(raw, local_rgb, gate):
    """Scale the existing update to the same whole-image absolute change budget."""
    delta = local_rgb - raw
    magnitude = np.abs(delta)
    mass = float(magnitude.sum(dtype=np.float64))
    target = float(magnitude[gate].sum(dtype=np.float64))
    scale = target / mass if mass else 0.0
    return raw + np.float32(scale) * delta, scale, target


def depth_jumps(depth, ratio):
    horizontal = np.maximum(depth[:, :-1], depth[:, 1:]) > ratio * np.minimum(depth[:, :-1], depth[:, 1:])
    vertical = np.maximum(depth[:-1, :], depth[1:, :]) > ratio * np.minimum(depth[:-1, :], depth[1:, :])
    return horizontal, vertical


def texture_opportunities(truth, valid, mag, raw, relative_range, ratio, gradient_percentile):
    """Fix the scoring pairs before comparing methods and use no GT at inference."""
    kernel = np.ones((3, 3), np.uint8)
    safe = np.where(valid, truth, 0).astype(np.float32)
    minimum = cv2.erode(safe, kernel)
    maximum = cv2.dilate(safe, kernel)
    flat = (cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0)
    flat &= maximum < (1 + relative_range) * minimum
    threshold = float(np.percentile(mag[valid], gradient_percentile))
    strong = (mag >= threshold) & (mag > 0)
    original_h, original_v = depth_jumps(raw, ratio)
    return (
        flat[:, :-1] & flat[:, 1:] & (strong[:, :-1] | strong[:, 1:]) & ~original_h,
        flat[:-1, :] & flat[1:, :] & (strong[:-1, :] | strong[1:, :]) & ~original_v,
    )
