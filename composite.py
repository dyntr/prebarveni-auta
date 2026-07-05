#!/usr/bin/env python3
"""Pass 2: build paint masks from cached YOLO masks, temporally smooth, recolor.
Usage: python3 composite.py <opencv_hue> [sat_scale]"""
import cv2, numpy as np, glob, os, sys, time

HUE = int(sys.argv[1]) if len(sys.argv) > 1 else 115
SAT = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

frames = sorted(glob.glob("frames_in/*.png"))
os.makedirs("alpha", exist_ok=True)
os.makedirs("frames_out", exist_ok=True)

def build_alpha(img, veh, per):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    core  = ((H >= 5) & (H <= 22) & (S >= 185) & (V >= 45)).astype(np.uint8)
    aggro = ((H >= 3) & (H <= 28) & (S >= 55) & (V >= 28)).astype(np.uint8)
    # protect the person with a small 4px buffer (covers mask edges/hair flyaways)
    per_d4 = cv2.dilate(per, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4)), 1)
    aggro &= (per_d4 == 0); core &= (per_d4 == 0)
    anchor = ((core > 0) | (veh > 0)).astype(np.uint8)
    n, labels = cv2.connectedComponents(aggro, connectivity=8)
    keep = np.zeros(n, bool); keep[np.unique(labels[anchor > 0])] = True; keep[0] = False
    mask = keep[labels].astype(np.uint8); mask |= core
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask &= (per_d4 == 0)
    # rim cleanup: inside the protection buffer, recolor unambiguous paint (S>=180)
    # but never the true person mask -> kills orange slivers at hand/arm-on-door
    ring = (per_d4 > 0) & (per == 0)
    strong = (H >= 5) & (H <= 22) & (S >= 180) & (V >= 60)
    mask |= (strong & (veh > 0) & ring).astype(np.uint8)
    mask = cv2.GaussianBlur((mask * 255).astype(np.uint8), (0, 0), 1.5)
    return mask

# --- Pass 2a: raw alphas ---
t0 = time.time()
for i, fp in enumerate(frames):
    img = cv2.imread(fp)
    packed = cv2.imread(os.path.join("masks", os.path.basename(fp)))
    veh = (packed[..., 0] > 127).astype(np.uint8)
    per = (packed[..., 1] > 127).astype(np.uint8)
    a = build_alpha(img, veh, per)
    cv2.imwrite(os.path.join("alpha", os.path.basename(fp)), a)
    if (i + 1) % 100 == 0: print(f"  alpha {i+1}/{len(frames)}", flush=True)
print(f"alphas done {time.time()-t0:.0f}s", flush=True)

# --- Pass 2b: temporal smooth (3-frame mean) + recolor ---
names = [os.path.basename(f) for f in frames]
for i, fp in enumerate(frames):
    img = cv2.imread(fp)
    a_cur = cv2.imread(os.path.join("alpha", names[i]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    acc = a_cur.copy(); cnt = 1.0
    if i > 0:
        acc += cv2.imread(os.path.join("alpha", names[i-1]), cv2.IMREAD_GRAYSCALE).astype(np.float32); cnt += 1
    if i < len(frames) - 1:
        acc += cv2.imread(os.path.join("alpha", names[i+1]), cv2.IMREAD_GRAYSCALE).astype(np.float32); cnt += 1
    alpha = (acc / cnt) / 255.0

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = HUE
    if SAT != 1.0:
        hsv[..., 1] = np.clip(hsv[..., 1] * SAT, 0, 255)
    new_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    a3 = alpha[..., None]
    out = img.astype(np.float32) * (1 - a3) + new_bgr * a3
    cv2.imwrite(os.path.join("frames_out", names[i]), np.clip(out, 0, 255).astype(np.uint8))
    if (i + 1) % 100 == 0: print(f"  recolor {i+1}/{len(frames)}", flush=True)
print(f"ALL DONE {time.time()-t0:.0f}s", flush=True)
