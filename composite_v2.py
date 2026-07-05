#!/usr/bin/env python3
"""Recolor v2 (two-pass, temporally smoothed).

Pass A: per frame compute
  - paint alpha = ALL car paint (vivid core + shadowed orange connected to car)   -> palpha/
  - person matte = YOLO person, colour-snapped (drop orange car paint at edge),
                   skin-guarded (never drop skin)                                 -> pmatte/
Pass B: composite with 3-frame temporal averaging of both masks:
  recolor all paint (no person hole -> no orange halo), then stamp ORIGINAL
  person back (-> no new colour on the person).

Usage:
  python3 composite_v2.py passA
  python3 composite_v2.py passB <hue> <outdir>
  python3 composite_v2.py test  <hue> <outdir>
"""
import cv2, numpy as np, glob, os, sys

def ell(n): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

def skin_mask(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Cr, Cb = ycc[..., 1], ycc[..., 2]
    S = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    # broad skin detector (incl. orange-cast / shadowed skin) but excluding vivid car paint
    sk = (Cr >= 133) & (Cr <= 182) & (Cb >= 80) & (Cb <= 136) & (S < 185)
    # grow a little so skin edges are fully protected
    return cv2.dilate(sk.astype(np.uint8), ell(5), 1) > 0

def _fill_holes(mask):
    """Fill regions fully enclosed by the mask (glass/cowl/trim inside the car body)."""
    h, w = mask.shape
    inv = (mask == 0).astype(np.uint8)
    ff = inv.copy(); m2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, m2, (0, 0), 0)   # reachable-from-border background -> 0
    holes = (inv == 1) & (ff == 1)     # enclosed (unreachable) holes
    return ((mask > 0) | holes).astype(np.uint8)

def paint_alpha(img, veh, per=None):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    core  = ((H >= 5) & (H <= 22) & (S >= 185) & (V >= 45)).astype(np.uint8)
    # low-sat orange too, so shadowed cabin/interior (seats, door cards seen through
    # the glass/door opening) is captured along with the bright exterior paint
    aggro = ((H >= 3) & (H <= 28) & (S >= 45) & (V >= 28)).astype(np.uint8)
    # the person must not act as a bridge from the car to the orange-ish background
    if per is not None:
        per_d = cv2.dilate((per > 0).astype(np.uint8), ell(7), 1)
        aggro[per_d > 0] = 0
    anchor = ((core > 0) | (veh > 0)).astype(np.uint8)
    n, labels = cv2.connectedComponents(aggro, connectivity=8)
    keep = np.zeros(n, bool); keep[np.unique(labels[anchor > 0])] = True; keep[0] = False
    mask = keep[labels].astype(np.uint8); mask |= core
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  ell(3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ell(11))
    mask = _fill_holes(mask)           # capture enclosed glass/cowl/interior/reflections
    return cv2.GaussianBlur((mask * 255).astype(np.uint8), (0, 0), 1.5)

def person_matte(img, per):
    per = (per > 0).astype(np.uint8)
    if per.sum() == 0:
        return np.zeros(img.shape[:2], np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    skin = skin_mask(img)
    # remove car paint from the matte so it is never pasted back through the person:
    #  (a) any non-skin orange (S>=110), and
    #  (b) vivid orange (S>=185) even next to skin -- real skin is < 185, so this is
    #      safe and kills bright-paint slivers hugging the arm/hand/collar.
    remove = ((H >= 3) & (H <= 26) & (S >= 110) & (V >= 45) & (~skin)) | \
             ((H >= 5) & (H <= 22) & (S >= 185) & (V >= 45))
    m = (per > 0) & (~remove)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ell(3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ell(3))
    return cv2.GaussianBlur((m * 255).astype(np.uint8), (0, 0), 1.2)

def composite(img, pa, pm, hue):
    pa = pa.astype(np.float32) / 255.0; pm = pm.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32); hsv[..., 0] = hue
    rec = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    under = img.astype(np.float32) * (1 - pa[..., None]) + rec * pa[..., None]
    out = under * (1 - pm[..., None]) + img.astype(np.float32) * pm[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

def _mean3(d, names, i):
    acc = cv2.imread(os.path.join(d, names[i]), cv2.IMREAD_GRAYSCALE).astype(np.float32); c = 1.0
    if i > 0:               acc += cv2.imread(os.path.join(d, names[i-1]), cv2.IMREAD_GRAYSCALE).astype(np.float32); c += 1
    if i < len(names) - 1:  acc += cv2.imread(os.path.join(d, names[i+1]), cv2.IMREAD_GRAYSCALE).astype(np.float32); c += 1
    return (acc / c).astype(np.uint8)

if __name__ == "__main__":
    mode = sys.argv[1]
    frames = sorted(glob.glob("frames_in/*.png")); names = [os.path.basename(f) for f in frames]
    if mode == "passA":
        os.makedirs("palpha", exist_ok=True); os.makedirs("pmatte", exist_ok=True)
        for i, fp in enumerate(frames):
            img = cv2.imread(fp); pk = cv2.imread("masks/" + names[i])
            cv2.imwrite("palpha/" + names[i], paint_alpha(img, pk[..., 0] > 127, pk[..., 1] > 127))
            cv2.imwrite("pmatte/" + names[i], person_matte(img, pk[..., 1] > 127))
            if (i + 1) % 150 == 0: print(f"  A {i+1}/{len(frames)}", flush=True)
        print("PASSA_DONE", flush=True)
    elif mode == "passB":
        hue = int(sys.argv[2]); out = sys.argv[3]; os.makedirs(out, exist_ok=True)
        for i, fp in enumerate(frames):
            img = cv2.imread(fp)
            pa = _mean3("palpha", names, i)   # paint mask: temporally smoothed (car is stable)
            pm = cv2.imread("pmatte/" + names[i], cv2.IMREAD_GRAYSCALE)  # person: per-frame (follows motion, no ghost)
            cv2.imwrite(out + "/" + names[i], composite(img, pa, pm, hue))
            if (i + 1) % 150 == 0: print(f"  B {i+1}/{len(frames)}", flush=True)
        print("PASSB_DONE", flush=True)
    elif mode == "test":
        hue = int(sys.argv[2]); out = sys.argv[3]; os.makedirs(out, exist_ok=True)
        for name in ["0001.png","0004.png","0006.png","0008.png","0030.png","0130.png"]:
            img = cv2.imread("frames_in/" + name); pk = cv2.imread("masks/" + name)
            pa = paint_alpha(img, pk[..., 0] > 127, pk[..., 1] > 127); pm = person_matte(img, pk[..., 1] > 127)
            cv2.imwrite(out + "/" + name, composite(img, pa, pm, hue))
        print("test done", flush=True)
