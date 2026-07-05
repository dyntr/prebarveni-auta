#!/usr/bin/env python3
"""Recolor the car: shift only HUE of masked paint, preserve saturation & value
so highlights, reflections, shadows and gradients are fully retained."""
import cv2
import numpy as np
from carcolor_mask import build_mask

# target colors as OpenCV hue (0-180). sat_scale tweaks vividness (1.0 = keep original)
COLORS = {
    "blue":   {"hue": 115, "sat_scale": 1.00},
    "teal":   {"hue": 92,  "sat_scale": 1.00},
    "green":  {"hue": 60,  "sat_scale": 1.00},
    "red":    {"hue": 178, "sat_scale": 1.00},
    "purple": {"hue": 140, "sat_scale": 1.00},
}

def recolor(img, hue, sat_scale=1.0, mask=None):
    if mask is None:
        mask = build_mask(img, feather=True)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    new = hsv.copy()
    new[..., 0] = hue
    if sat_scale != 1.0:
        new[..., 1] = np.clip(new[..., 1] * sat_scale, 0, 255)
    new_bgr = cv2.cvtColor(new.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    orig = img.astype(np.float32)
    a = (mask.astype(np.float32) / 255.0)[..., None]
    out = orig * (1 - a) + new_bgr * a
    return np.clip(out, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    frames = ["carcolor_frames/f_001.png", "carcolor_frames/f_006.png", "carcolor_frames/f_011.png"]
    for fp in frames:
        img = cv2.imread(fp)
        mask = build_mask(img, feather=True)
        for name, c in COLORS.items():
            out = recolor(img, c["hue"], c["sat_scale"], mask=mask)
            op = fp.replace("carcolor_frames/", f"carcolor_frames/cand_{name}_")
            cv2.imwrite(op, out)
        print(f"{fp}: rendered {len(COLORS)} candidates")
