#!/usr/bin/env python3
"""Pass 1: cache YOLOv8-seg vehicle+person masks for every frame."""
import cv2, numpy as np, glob, os, sys, time
from ultralytics import YOLO

model = YOLO("yolov8x-seg.pt")
VEH = {2, 5, 7}; PER = {0}
frames = sorted(glob.glob("frames_in/*.png"))
print(f"frames: {len(frames)}", flush=True)
t0 = time.time()
for i, fp in enumerate(frames):
    img = cv2.imread(fp)
    h, w = img.shape[:2]
    r = model.predict(img, imgsz=1280, conf=0.25, retina_masks=True, verbose=False)[0]
    veh = np.zeros((h, w), np.uint8); per = np.zeros((h, w), np.uint8)
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            mm = (m > 0.5).astype(np.uint8)
            if mm.shape != (h, w):
                mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
            if c in VEH: veh |= mm
            elif c in PER: per |= mm
    packed = np.zeros((h, w, 3), np.uint8)
    packed[..., 0] = veh * 255   # B = vehicle
    packed[..., 1] = per * 255   # G = person
    out = os.path.join("masks", os.path.basename(fp))
    cv2.imwrite(out, packed)
    if (i + 1) % 25 == 0 or i == 0:
        el = time.time() - t0
        eta = el / (i + 1) * (len(frames) - i - 1)
        print(f"  {i+1}/{len(frames)}  veh={100*veh.mean():.0f}% per={100*per.mean():.0f}%  "
              f"elapsed={el:.0f}s eta={eta:.0f}s", flush=True)
print(f"DONE in {time.time()-t0:.0f}s", flush=True)
