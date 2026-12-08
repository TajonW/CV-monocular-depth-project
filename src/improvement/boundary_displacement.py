"""RGB-guided, bounded backward resampling of existing depth transitions."""

from itertools import product

import cv2
import numpy as np

from .depth_sharpening import PROFILE_COORDINATES, cross_sections, profile_metrics, sample_depth
from .rgb_edge_agreement import gradient_ridges


def offsets(radius):
    return [(j, i) for j, i in product(range(-radius, radius + 1), repeat=2)
            if j*j + i*i <= radius*radius]


def neighbors(y, x, oy, ox, shape):
    yy, xx = y + oy, x + ox
    ids = np.flatnonzero((yy >= 0) & (yy < shape[0]) & (xx >= 0) & (xx < shape[1]))
    return ids, yy[ids], xx[ids]


def match_targets(y, x, nx, ny, rgb_ridges, rx, ry, cfg):
    """Select the nearest compatible ridge along a depth normal."""
    best = np.full(len(y), np.inf, np.float32)
    opposite = [np.full_like(best, np.inf), np.full_like(best, np.inf)]
    displacement = np.zeros_like(best)
    target = np.column_stack((y, x)).astype(np.int32)
    threshold = np.cos(np.deg2rad(cfg["max_normal_angle_deg"]))
    for oy, ox in offsets(cfg["match_radius_px"]):
        ids, yy, xx = neighbors(y, x, oy, ox, rgb_ridges.shape)
        normal = ox * nx[ids] + oy * ny[ids]
        tangent = np.abs(oy * nx[ids] - ox * ny[ids])
        compatible = (rgb_ridges[yy, xx] & (tangent <= cfg["tangent_tolerance_px"])
                      & (np.abs(rx[yy, xx] * nx[ids] + ry[yy, xx] * ny[ids]) >= threshold))
        ids, yy, xx, normal, tangent = (a[compatible] for a in (ids, yy, xx, normal, tangent))
        cost = np.abs(normal) + .25 * tangent
        for table, sign in zip(opposite, (normal < 0, normal > 0), strict=True):
            entries = ids[sign]
            table[entries] = np.minimum(table[entries], cost[sign])
        closer = cost < best[ids]
        at = ids[closer]
        best[at], displacement[at] = cost[closer], normal[closer]
        target[at, 0], target[at, 1] = yy[closer], xx[closer]
    rival = np.where(displacement > 0, opposite[0], opposite[1])
    unambiguous = rival > best + cfg["opposite_match_margin_px"]
    accepted = np.isfinite(best) & unambiguous & (np.abs(displacement) >= cfg["minimum_shift_px"])
    return displacement, target, accepted


def coherent_offsets(shape, y, x, nx, ny, shift, selected, cfg):
    """Require agreement with a nearby anchor along the same local contour."""
    yy, xx, ax, ay, value = (a[selected] for a in (y, x, nx, ny, shift))
    index_map = np.full(shape, -1, np.int32)
    index_map[yy, xx] = np.arange(len(yy))
    adjacency = offsets(cfg["coherence_radius_px"])
    support = np.full((len(yy), len(adjacency)), np.nan, np.float32)
    angle = np.cos(np.deg2rad(cfg["max_normal_angle_deg"]))
    for column, (oy, ox) in enumerate(adjacency):
        ids, row, col = neighbors(yy, xx, oy, ox, shape)
        other = index_map[row, col]
        along = (other >= 0) & (np.abs(ox * ax[ids] + oy * ay[ids]) <= cfg["tangent_tolerance_px"])
        ids, other = ids[along], other[along]
        same_normal = ax[ids] * ax[other] + ay[ids] * ay[other] >= angle
        consistent = ((value[ids] * value[other] > 0)
                      & (np.abs(value[ids] - value[other]) <= cfg["coherence_max_shift_difference_px"]))
        keep = same_normal & consistent
        support[ids[keep], column] = value[other[keep]]
    agreed = (np.isfinite(support).sum(axis=1) >= 2)
    result = np.zeros_like(shift)
    result[np.flatnonzero(selected)[agreed]] = np.nanmedian(support[agreed], axis=1)
    return result


def displacement_limits(raw, band, y, x, nx, ny, shift, cfg):
    """Use the actual 10–90% interval and require room for its full shift and fade."""
    valid_ids = np.flatnonzero(shift != 0)
    yy, xx, ax, ay = (a[valid_ids].astype(np.float32) for a in (y, x, nx, ny))
    lines = cross_sections(raw, yy, xx, ax, ay, PROFILE_COORDINATES, 0)
    stats = profile_metrics(lines, cfg["depth_jump_ratio"])
    reliable = np.isfinite(stats[:, 0]) & (np.abs(stats[:, 0]) <= 2.5)
    ids, lines = valid_ids[reliable], lines[reliable]
    near, far = np.median(lines[:, :4], axis=1), np.median(lines[:, -4:], axis=1)
    normalized = (lines - near[:, None]) / (far - near)[:, None]
    limits = []
    for level in (.1, .9):
        right = np.argmax(normalized > level, axis=1)
        a, b = normalized[np.arange(len(ids)), right-1], normalized[np.arange(len(ids)), right]
        limits.append(PROFILE_COORDINATES[right-1] + (level - a) / (b - a))
    pad = cfg["transition_padding_px"]
    low = limits[0] + np.minimum(shift[ids], 0) - pad
    high = limits[1] + np.maximum(shift[ids], 0) + pad
    fade = np.abs(shift[ids]) + cfg["taper_extra_px"]
    offsets_px = np.linspace(0, 1, 65, dtype=np.float32)
    samples = (low-fade)[:, None] + (high-low+2*fade)[:, None] * offsets_px
    ys = np.rint(y[ids, None] + ny[ids, None] * samples).astype(np.intp)
    xs = np.rint(x[ids, None] + nx[ids, None] * samples).astype(np.intp)
    in_image = ((ys >= 0) & (ys < raw.shape[0]) & (xs >= 0) & (xs < raw.shape[1])).all(axis=1)
    available = np.flatnonzero(in_image)
    inside = available[band[ys[available], xs[available]].all(axis=1)]
    return ids[inside], low[inside], high[inside], fade[inside]


def folded_pixels(dx, dy, min_step):
    """Find sampled adjacent steps whose projection on the original direction collapses."""
    bad = np.zeros(dx.shape, bool)
    for oy, ox in ((0, 1), (1, 0), (1, 1), (1, -1)):
        width0 = slice(None, -1) if ox == 1 else slice(1, None) if ox == -1 else slice(None)
        width1 = slice(1, None) if ox == 1 else slice(None, -1) if ox == -1 else slice(None)
        a = (slice(None, -1) if oy else slice(None), width0)
        b = (slice(1, None) if oy else slice(None), width1)
        norm = ox*ox + oy*oy
        projected_loss = ox * (dx[b] - dx[a]) + oy * (dy[b] - dy[a])
        collapsed = projected_loss >= norm * (1 - min_step)
        bad[a] |= collapsed
        bad[b] |= collapsed
    return bad


def displacement_field(raw, gray, band, coordinates, cfg):
    """Return a common taper, full-strength offsets and diagnostic support."""
    mag, rx, ry, rgb_ridges = gradient_ridges(gray, coordinates)
    _, dx, dy, depth_ridges = gradient_ridges(np.log(np.maximum(raw, 1e-6)), coordinates)
    positive = cv2.erode((raw > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    y, x = np.nonzero(depth_ridges & band & positive)
    nx, ny = dx[y, x], dy[y, x]
    threshold = float(np.percentile(mag[band], cfg["rgb_gradient_percentile"])) if band.any() else np.inf
    rgb_ridges &= band & (mag >= threshold)
    shift, target, selected = match_targets(y, x, nx, ny, rgb_ridges, rx, ry, cfg)
    smooth = coherent_offsets(raw.shape, y, x, nx, ny, shift, selected, cfg)
    active, low, high, fade = displacement_limits(raw, band, y, x, nx, ny, smooth, cfg)
    taper, ux, uy = (np.zeros_like(raw) for _ in range(3))
    dropped = 0
    if len(active):
        seeds = np.ones(raw.shape, np.uint8)
        seeds[y, x] = 0
        _, links = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        slots = np.full(len(y), -1, np.int32)
        slots[active] = np.arange(len(active))
        owner = np.full(int(links.max())+1, -1, np.int32)
        owner[links[y, x]] = slots
        yy, xx = np.nonzero(band & (owner[links] >= 0))
        patch = owner[links[yy, xx]]
        seed = active[patch]
        ox, oy = xx - x[seed], yy - y[seed]
        t = ox * nx[seed] + oy * ny[seed]
        along = np.abs(oy * nx[seed] - ox * ny[seed])
        # Cap extrapolation away from the ends of a supported contour.
        m = np.clip(1 - np.maximum(np.maximum(low[patch]-t, t-high[patch]), 0) / fade[patch], 0, 1)
        m *= np.clip((cfg["coherence_radius_px"] + 2 - along) / 3, 0, 1)
        taper[yy, xx] = m
        # Also fade toward the ends of the actual discrete update mask.
        interior = cv2.distanceTransform((taper > 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        taper[yy, xx] = np.minimum(taper[yy, xx], interior[yy, xx] / fade[patch])
        factor = taper[yy, xx] * smooth[seed]
        ux[yy, xx], uy[yy, xx] = factor * nx[seed], factor * ny[seed]
        yy, xx = np.nonzero(taper > 0)
        bad = folded_pixels(ux, uy, cfg["min_source_step_fraction"])
        for strength in sorted({*cfg["strengths"], cfg["pilot_strength"], 1.}):
            sy = yy.astype(np.float32) - np.float32(strength) * uy[yy, xx]
            sx = xx.astype(np.float32) - np.float32(strength) * ux[yy, xx]
            bad[yy, xx] |= ~np.isfinite(sample_depth(raw, sy, sx))
        if (bad & (taper > 0)).any():
            _, components = cv2.connectedComponents((taper > 0).astype(np.uint8), connectivity=8)
            reject = np.unique(components[bad & (taper > 0)])
            failed = np.isin(components, reject)
            dropped = int(failed.sum())
            taper[failed] = ux[failed] = uy[failed] = 0
        if folded_pixels(ux, uy, cfg["min_source_step_fraction"]).any():
            raise ValueError("A collapsed source step survived component rejection")
    return dict(taper=taper, ux=ux, uy=uy, gray_magnitude=mag, rgb_ridges=rgb_ridges,
                depth_anchor_count=len(y), matched_anchor_count=int(selected.sum()),
                coherent_anchor_count=int(np.count_nonzero(smooth)), eligible_anchor_count=len(active),
                retained_anchor_count=int(np.count_nonzero(taper[y[active], x[active]])),
                rejected_pixels=dropped, anchors=np.column_stack((y[active], x[active])),
                targets=target[active], signed_shifts=smooth[active])


def relocate(raw, field, strength):
    y, x = np.nonzero(field["taper"] > 0)
    output = raw.copy()
    source_y = y.astype(np.float32) - np.float32(strength) * field["uy"][y, x]
    source_x = x.astype(np.float32) - np.float32(strength) * field["ux"][y, x]
    sampled = sample_depth(raw, source_y, source_x)
    if not np.isfinite(sampled).all():
        raise ValueError("Warp requested an invalid or nonpositive depth sample")
    output[y, x] = sampled
    return output
