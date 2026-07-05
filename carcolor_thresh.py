#!/usr/bin/env python3
"""Test several saturation thresholds to separate car paint from sunlit skin."""
import cv2
import numpy as np

frames = ["carcolor_frames/f_001.png", "carcolor_frames/f_011.png"]
H_LO, H_HI, V_LO = 5, 22, 40

for fp in frames:
    img = cv2.imread(fp)
    print(f"\n=== {fp} shape={img.shape} ===")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    base = (H >= H_LO) & (H <= H_HI) & (V >= V_LO)
    # S histogram within base orange-hue area
    svals = S[base]
    hist, edges = np.histogram(svals, bins=range(0, 257, 16))
    print("  S-hist (bin:count) within orange hue:")
    for c, e in zip(hist, edges):
        print(f"    {e:3d}-{e+15:3d}: {c}")
    for S_LO in (150, 175, 195, 215):
        mask = (base & (S >= S_LO)).astype(np.uint8) * 255
        overlay = img.copy()
        overlay[mask > 0] = (0, 255, 0)
        blend = cv2.addWeighted(img, 0.4, overlay, 0.6, 0)
        out = fp.replace("carcolor_frames/", f"carcolor_frames/m{S_LO}_")
        cv2.imwrite(out, blend)
        print(f"  S>={S_LO}: {100*(mask>0).mean():.1f}% -> {out}")
