#!/usr/bin/env python3
"""Exhaustive QA: scan every output frame for (1) recolor bleeding onto the person,
(2) leftover orange paint on the car."""
import cv2, numpy as np, glob, os

frames = sorted(glob.glob("frames_in/*.png"))
bleed, leftover = [], []
for fp in frames:
    name = os.path.basename(fp)
    out = cv2.imread(os.path.join("frames_out", name))
    packed = cv2.imread(os.path.join("masks", name))
    alpha = cv2.imread(os.path.join("alpha", name), cv2.IMREAD_GRAYSCALE)
    veh = packed[..., 0] > 127
    per = packed[..., 1] > 127

    # (1) bleed: recolored pixels (alpha high) that fall on the person
    per_core = cv2.erode(per.astype(np.uint8),
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), 1) > 0
    bleed_px = int(((alpha > 60) & per_core).sum())
    if bleed_px > 200:
        bleed.append((name, bleed_px))

    # (2) leftover: still-orange, saturated paint inside vehicle, not person
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    orange = (H >= 5) & (H <= 22) & (S >= 150) & (V >= 60)
    left_px = int((orange & veh & (~per)).sum())
    if left_px > 600:
        leftover.append((name, left_px))

print(f"frames scanned: {len(frames)}")
print(f"\n== person-bleed frames (>200px): {len(bleed)} ==")
for n, p in sorted(bleed, key=lambda x: -x[1])[:12]:
    print(f"   {n}: {p}px")
print(f"\n== leftover-orange frames (>600px): {len(leftover)} ==")
for n, p in sorted(leftover, key=lambda x: -x[1])[:12]:
    print(f"   {n}: {p}px")
