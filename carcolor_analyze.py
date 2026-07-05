#!/usr/bin/env python3
"""Analyze HSV distribution and preview the orange-car mask."""
import cv2
import numpy as np
import sys

frames = ["carcolor_frames/f_001.png", "carcolor_frames/f_006.png", "carcolor_frames/f_011.png"]

# Orange car paint thresholds (OpenCV HSV: H 0-180, S 0-255, V 0-255)
H_LO, H_HI = 5, 22
S_LO = 140      # high saturation -> excludes skin & pale salmon shirt
V_LO = 40

for fp in frames:
    img = cv2.imread(fp)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((H >= H_LO) & (H <= H_HI) & (S >= S_LO) & (V >= V_LO)).astype(np.uint8) * 255

    # stats of masked region
    if mask.sum() > 0:
        m = mask > 0
        print(f"\n{fp}: masked px = {m.sum()} ({100*m.mean():.1f}% of frame)")
        print(f"   H within mask: min={H[m].min()} max={H[m].max()} mean={H[m].mean():.1f}")
        print(f"   S within mask: min={S[m].min()} max={S[m].max()} mean={S[m].mean():.1f}")
        print(f"   V within mask: min={V[m].min()} max={V[m].max()} mean={V[m].mean():.1f}")
    else:
        print(f"\n{fp}: EMPTY MASK")

    # overlay: tint masked area bright green so we can see exactly what's selected
    overlay = img.copy()
    overlay[mask > 0] = (0, 255, 0)
    blend = cv2.addWeighted(img, 0.45, overlay, 0.55, 0)
    out = fp.replace("carcolor_frames/", "carcolor_frames/mask_").replace(".png", ".png")
    cv2.imwrite(out, blend)
    print(f"   -> wrote overlay {out}")
