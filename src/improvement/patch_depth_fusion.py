"""Boundary-targeted patches, prediction-only scale alignment and depth fusion."""

import hashlib

import numpy as np


def patch_taper(height, width, fade):
    y, x = np.indices((height, width), dtype=np.float32)
    distance = np.minimum(np.minimum(y, height - 1 - y), np.minimum(x, width - 1 - x))
    t = np.minimum(distance / fade, 1)
    return t * t * (3 - 2 * t)


def select_patches(weights, height, width, fade, limit):
    h, w = weights.shape
    stride_y, stride_x = height // 2, width // 2
    y_starts = sorted(set(range(0, h - height + 1, stride_y)) | {h - height})
    x_starts = sorted(set(range(0, w - width + 1, stride_x)) | {w - width})
    candidates = [(y, x, y + height, x + width) for y in y_starts for x in x_starts]
    uncovered = weights.copy()
    result = []
    for _ in range(limit):
        score = [float(uncovered[y+fade:y1-fade, x+fade:x1-fade].sum()) for y, x, y1, x1 in candidates]
        best = int(np.argmax(score))
        if score[best] <= 0:
            break
        y, x, y1, x1 = candidates.pop(best)
        result.append((y, x, y1, x1))
        uncovered[y+fade:y1-fade, x+fade:x1-fade] = 0
        if not candidates:
            break
    return np.asarray(result, np.int32).reshape(-1, 4)


def align_patch(full, weights, patch, taper, min_fraction):
    valid = (taper == 1) & (weights == 0) & (full > 0) & (patch > 0) & np.isfinite(patch)
    count = int(valid.sum())
    if count < max(1, np.ceil(min_fraction * patch.size)):
        return None, None, count
    reference = full[valid].astype(np.float64)
    estimate = patch[valid].astype(np.float64)
    scale = float(np.median(reference / estimate))
    residual = float(np.median(np.abs(estimate * scale - reference) / reference))
    return scale, residual, count


def align_patches(full, weights, boxes, patches, taper, min_fraction):
    return [align_patch(full[y:y1, x:x1], weights[y:y1, x:x1], patch, taper, min_fraction)
            for (y, x, y1, x1), patch in zip(boxes, patches, strict=True)]


def fuse(full, weights, boxes, patches, alignment, taper, limit, residual_max, alpha, use_scale=True):
    numer = np.zeros_like(full)
    denom = np.zeros_like(full)
    maximum = np.zeros_like(full)
    jitter_band = np.zeros_like(full, dtype=bool)
    accepted = []
    for i, ((y, x, y1, x1), patch, (scale, residual, _)) in enumerate(zip(boxes, patches, alignment, strict=True)):
        if i >= limit:
            break
        if scale is None or residual > residual_max:
            continue
        accepted.append(i)
        crop = np.s_[y:y1, x:x1]
        valid = np.isfinite(patch) & (patch > 0)
        weight = taper * valid
        candidate = np.where(valid, patch, 0.) * np.float32(scale if use_scale else 1.)
        numer[crop] += weight * candidate
        denom[crop] += weight
        np.maximum(maximum[crop], weight, out=maximum[crop])
        jitter_band[crop] |= (taper > 0) & (taper < 1)
    candidate = np.divide(numer, denom, out=full.copy(), where=denom > 0)
    depth = full + (np.float32(alpha) * weights * maximum) * (candidate - full)
    if not np.isfinite(depth).all():
        raise ValueError("Nonfinite patch fusion")
    return depth, maximum, jitter_band, accepted


def depth_digest(depth):
    return hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest()
