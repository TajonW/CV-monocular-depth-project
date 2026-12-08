"""Fixed eight-neighbor smoothing guided by supported depth-normal directions."""

from itertools import product

import cv2
import numpy as np

from .depth_sharpening import cross_sections, reference_profiles
from .rgb_edge_agreement import gradient_ridges, match_edges, update_gate


def coherent_normals(seed, nx, ny, radius, minimum):
    """Pool sign-independent normals using the angle-doubling representation."""
    size = (2*radius+1,)*2
    support = seed.astype(np.float32)

    def local_sum(values):
        return cv2.boxFilter(values, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)

    count = local_sum(support)
    u = local_sum(support * (nx*nx - ny*ny))
    v = local_sum(support * (2*nx*ny))
    norm = np.hypot(u, v)
    coherence = np.divide(norm, count, out=np.zeros_like(norm), where=count > 0)
    angle = np.arctan2(v, u) * .5
    return np.cos(angle), np.sin(angle), (count > 0) & (coherence >= minimum), coherence


def support_field(raw, gray, weights, coordinates, radius, angle, expansion, percentile, coherence_limit):
    band = weights > 0
    anchors, scores, _, magnitude = match_edges(gray, raw, band, [radius], percentile, coordinates)
    supported, count = update_gate(band, anchors, scores[radius], expansion, angle)
    threshold = np.cos(np.deg2rad(angle))
    accepted = scores[radius] >= threshold
    y, x = anchors
    seed = np.zeros(band.shape, bool)
    seed[y[accepted], x[accepted]] = True
    _, nx, ny, _ = gradient_ridges(np.log(np.maximum(raw, 1e-6)), coordinates)
    nx, ny, reliable, coherence = coherent_normals(seed, nx, ny, expansion, coherence_limit)
    gate = supported & reliable & (raw > 0)
    return dict(gate=gate, matched_gate=supported, nx=nx, ny=ny, coherence=coherence,
                rgb_magnitude=magnitude, matched_anchors=count)


class NeighborSmoother:
    def __init__(self, raw, weights, gate, nx, ny, alpha):
        self.raw = raw
        self.centers = np.flatnonzero(gate)
        self.anchor = raw.ravel()[self.centers]
        self.mix = np.float32(alpha) * weights.ravel()[self.centers]
        y, x = np.unravel_index(self.centers, raw.shape)
        normals_x, normals_y = nx[y, x], ny[y, x]
        neighbors, spatial, tangent = [], [], []
        for dy, dx in product((-1, 0, 1), repeat=2):
            if dy == dx == 0:
                continue
            distance = np.float32(np.hypot(dx, dy))
            yy, xx = y+dy, x+dx
            valid = (yy >= 0) & (yy < raw.shape[0]) & (xx >= 0) & (xx < raw.shape[1])
            index = np.where(valid, yy*raw.shape[1]+xx, self.centers)
            valid &= raw.ravel()[index] > 0
            neighbors.append(index)
            spatial.append(valid.astype(np.float32) / distance)
            tangential_dot = (-normals_y*dx + normals_x*dy) / distance
            tangent.append(np.minimum(tangential_dot**2, 1))
        self.neighbors = np.asarray(neighbors)
        self.spatial = np.asarray(spatial)
        self.tangent = np.asarray(tangent)

    def at_iterations(self, rho, iterations):
        rho = np.float32(rho)
        weights = self.spatial * (rho + (1-rho)*self.tangent)
        totals = weights.sum(axis=0)
        np.divide(weights, totals, out=weights, where=totals > 0)
        depth = self.raw.ravel().copy()
        results = {}
        for i in range(1, max(iterations)+1):
            difference = depth[self.neighbors] - self.anchor
            depth[self.centers] = self.anchor + self.mix * (weights*difference).sum(axis=0)
            if i in iterations:
                results[i] = depth.reshape(self.raw.shape).copy()
        return results


def angle_comparison(raw, isotropic, directional):
    deltas = tuple(depth-raw for depth in (isotropic, directional))
    masses = [float(np.abs(d).sum(dtype=np.float64)) for d in deltas]
    target = min(masses)
    scales = [target/mass if mass > 0 else 1. for mass in masses]
    mapped = tuple(d if scale == 1. else raw+np.float32(scale)*delta
                   for d, delta, scale in zip((isotropic, directional), deltas, scales, strict=True))
    gap = max(abs(target-float(np.abs(d-raw).sum(dtype=np.float64))) for d in mapped)
    if gap > max(.005, target*.00005):
        raise ValueError(f"Equal-update precision differs by {gap}")
    return mapped, target, scales, gap


def along_references(truth, valid, gate, ratio, flat_relative):
    """Select fixed pairs one pixel apart along each side of true contours."""
    xyz, geometry = reference_profiles(truth, valid, ratio)
    normals = geometry[:, :1] + np.array([-4, -3, -2, 2, 3, 4], np.float32)
    target = np.where(valid, truth, np.nan)
    first, second = (cross_sections(target, *xyz, normals, t) for t in (-.5, .5))
    eligible = (np.isfinite(first) & np.isfinite(second)
                & (np.maximum(first, second) <= (1+flat_relative)*np.minimum(first, second)))
    y, x, nx, ny = (a[:, None] for a in xyz)
    inside = []
    for t in (-.5, .5):
        yy = np.rint(y + ny*normals + nx*t).astype(np.intp).clip(0, gate.shape[0]-1)
        xx = np.rint(x + nx*normals - ny*t).astype(np.intp).clip(0, gate.shape[1]-1)
        inside.append(gate[yy, xx])
    same_region = eligible & inside[0] & inside[1]
    return xyz, normals, first-second, eligible, same_region


def along_errors(depth, references):
    xyz, normals, target_difference, all_pairs, shared_pairs = references
    first, second = (cross_sections(depth, *xyz, normals, t) for t in (-.5, .5))
    discrepancy = np.abs(first-second-target_difference)
    return tuple(float(discrepancy[mask].mean()) if mask.any() else None for mask in (all_pairs, shared_pairs))
