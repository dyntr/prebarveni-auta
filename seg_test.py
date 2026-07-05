#!/usr/bin/env python3
"""Test YOLOv8-seg car/person masks on sample frames."""
import cv2, numpy as np, time
from ultralytics import YOLO

model = YOLO("yolov8x-seg.pt")
VEH = {2, 5, 7}   # car, bus, truck
PER = {0}         # person

def seg_masks(img):
    r = model.predict(img, imgsz=1280, conf=0.25, retina_masks=True, verbose=False)[0]
    h, w = img.shape[:2]
    veh = np.zeros((h, w), np.uint8)
    per = np.zeros((h, w), np.uint8)
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            mm = (m > 0.5).astype(np.uint8)
            if mm.shape != (h, w):
                mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
            if c in VEH: veh |= mm
            elif c in PER: per |= mm
    return veh, per

for fp in ["carcolor_frames/f_001.png", "carcolor_frames/f_006.png", "carcolor_frames/f_011.png"]:
    img = cv2.imread(fp)
    t = time.time()
    veh, per = seg_masks(img)
    dt = time.time() - t
    print(f"{fp}: veh={100*veh.mean():.1f}% per={100*per.mean():.1f}%  ({dt:.2f}s)")
    ov = img.copy()
    ov[veh > 0] = (0.5*ov[veh>0] + np.array([0,0,255])*0.5).astype(np.uint8)   # car -> red tint
    ov[per > 0] = (0.5*ov[per>0] + np.array([0,255,0])*0.5).astype(np.uint8)   # person -> green tint
    cv2.imwrite(fp.replace("carcolor_frames/","carcolor_frames/seg_"), ov)
