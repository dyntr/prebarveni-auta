#!/usr/bin/env python3
"""Fast recolor reusing cached alpha masks (skips YOLO + mask build).
Usage: python3 recolor_only.py <hue> <outdir>"""
import cv2, numpy as np, glob, os, sys

HUE = int(sys.argv[1]); OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
frames = sorted(glob.glob("frames_in/*.png"))
names = [os.path.basename(f) for f in frames]
for i, fp in enumerate(frames):
    img = cv2.imread(fp)
    acc = cv2.imread(os.path.join("alpha", names[i]), cv2.IMREAD_GRAYSCALE).astype(np.float32); cnt = 1.0
    if i > 0:
        acc += cv2.imread(os.path.join("alpha", names[i-1]), cv2.IMREAD_GRAYSCALE).astype(np.float32); cnt += 1
    if i < len(frames) - 1:
        acc += cv2.imread(os.path.join("alpha", names[i+1]), cv2.IMREAD_GRAYSCALE).astype(np.float32); cnt += 1
    alpha = ((acc / cnt) / 255.0)[..., None]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = HUE
    new = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    out = img.astype(np.float32) * (1 - alpha) + new * alpha
    cv2.imwrite(os.path.join(OUT, names[i]), np.clip(out, 0, 255).astype(np.uint8))
    if (i+1) % 150 == 0: print(f"  {i+1}/{len(frames)}", flush=True)
print("DONE", flush=True)
