"""Match signed gray-image ridges across Gaussian scales in native coordinates."""

from itertools import product

import cv2
import numpy as np

from .rgb_edge_agreement import gradient_ridges, update_gate


def offsets(radius):
    return sorted((dy*dy+dx*dx, dy, dx) for dy, dx in product(range(-radius, radius+1), repeat=2)
                  if dy*dy+dx*dx <= radius*radius)


def neighbors(y, x, dy, dx, shape):
    yy, xx = y+dy, x+dx
    ids = np.flatnonzero((yy >= 0) & (yy < shape[0]) & (xx >= 0) & (xx < shape[1]))
    return ids, yy[ids], xx[ids]


def ridges(image, band, percentile, coordinates):
    mag, nx, ny, ridge = gradient_ridges(image, coordinates)
    threshold = float(np.percentile(mag[band], percentile)) if band.any() else np.inf
    return ridge & band & (mag >= threshold), nx, ny, mag


def directional_nearest(source, target, radius, min_cosine):
    source_mask, sx, sy, _ = source
    target_mask, tx, ty, _ = target
    y, x = np.nonzero(source_mask)
    shape = source_mask.shape
    source_ids = np.ravel_multi_index((y, x), shape)
    nearest = np.full(len(y), -1, np.int32)
    dist2 = np.full(len(y), radius**2 + 1, np.int32)
    sx, sy = sx[y, x], sy[y, x]
    for distance, dy, dx in offsets(radius):
        ids, qy, qx = neighbors(y, x, dy, dx, shape)
        allowed = ((nearest[ids] < 0) & target_mask[qy, qx]
                   & (sx[ids]*tx[qy, qx] + sy[ids]*ty[qy, qx] >= min_cosine))
        chosen = ids[allowed]
        nearest[chosen] = qy[allowed]*shape[1] + qx[allowed]
        dist2[chosen] = distance
    return source_ids, nearest, dist2


def mutual_distances(fine, coarse, radius, angle_deg):
    threshold = np.cos(np.deg2rad(angle_deg))
    source, target, distance = directional_nearest(fine, coarse, radius, threshold)
    reverse_source, reverse_target, _ = directional_nearest(coarse, fine, radius, threshold)
    lookup = np.full(fine[0].size, -1, np.int32)
    lookup[reverse_source] = reverse_target
    candidates = np.flatnonzero(target >= 0)
    mutual = candidates[lookup[target[candidates]] == source[candidates]]
    out = np.full(fine[0].size, radius**2+1, np.int32)
    out[source[mutual]] = distance[mutual]
    return out.reshape(fine[0].shape)


def scale_votes(gray, band, coordinates, cfg, percentile, radii):
    """Count the original-scale detection plus its mutually matched counterparts."""
    fine = ridges(gray, band, percentile, coordinates)
    radius = max(radii)
    coarse = [ridges(cv2.GaussianBlur(gray, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101),
                     band, percentile, coordinates) for sigma in cfg["blur_sigmas_px"]]
    distances = [mutual_distances(fine, level, radius, cfg["cross_scale_angle_deg"]) for level in coarse]
    votes = {}
    for r in radii:
        votes[r] = fine[0].astype(np.uint8)
        for distance in distances:
            votes[r] += distance <= r*r
    return fine, coarse, votes


def depth_support(raw, band, fine, votes, coordinates, radius, angle_deg, expansion, required):
    fine_mask, ix, iy, _ = fine
    _, dx, dy, depth_ridges = gradient_ridges(np.log(np.maximum(raw, 1e-6)), coordinates)
    positive = cv2.erode((raw > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    y, x = np.nonzero(depth_ridges & band & positive)
    dx, dy = dx[y, x], dy[y, x]
    threshold = np.cos(np.deg2rad(angle_deg))
    original = np.zeros(len(y), bool)
    support = {r: np.zeros(len(y), np.uint8) for r in votes}
    for _, oy, ox in offsets(radius):
        ids, yy, xx = neighbors(y, x, oy, ox, band.shape)
        matches = fine_mask[yy, xx] & (np.abs(dx[ids]*ix[yy, xx] + dy[ids]*iy[yy, xx]) >= threshold)
        ids, yy, xx = ids[matches], yy[matches], xx[matches]
        original[ids] = True
        for r, vote_map in votes.items():
            support[r][ids] = np.maximum(support[r][ids], vote_map[yy, xx])
    single, total = update_gate(band, (y, x), np.where(original, 1, -1), expansion)
    results = {}
    for r, vote in support.items():
        for number in required:
            gate, count = update_gate(band, (y, x), np.where(vote >= number, 1, -1), expansion)
            if np.any(gate & ~single):
                raise ValueError("Cross-scale support must be contained in single-scale support")
            results[r, number] = (gate, count)
    return single, total, results
