"""A fixed depth-to-blur effect for comparing two depth predictions."""

import cv2
import numpy as np


def focus_depth(depth, x, y, radius=5):
    return float(np.median(depth[y - radius:y + radius + 1, x - radius:x + radius + 1]))


def background_blur(rgb, depth, focus_m, delay_m=0.12, ramp_m=0.75, sigma=6):
    """Keep the focal region sharp and increase blur behind it in depth."""
    frame = rgb.astype(np.float32)
    weight = np.clip((depth - focus_m - delay_m) / ramp_m, 0, 1)
    blurred_weight = cv2.GaussianBlur(weight, (0, 0), sigma)
    blurred = cv2.GaussianBlur(frame * weight[..., None], (0, 0), sigma)
    background = np.divide(blurred, np.maximum(blurred_weight, 1e-6)[..., None])
    return np.rint(np.clip(frame + weight[..., None] * (background - frame), 0, 255)).astype(np.uint8)
