#!/usr/bin/env python3
"""Final car-paint mask: aggressive orange (incl. reflections) MINUS person,
keeping only regions connected to vivid paint core or inside detected vehicle."""
import cv2, numpy as np
from ultralytics import YOLO

_MODEL = None
VEH = {2, 5, 7}   # car, bus, truck
PER = {0}         # person

def _model():
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO("yolov8x-seg.pt")
    return _MODEL

def yolo_masks(img):
    r = _model().predict(img, imgsz=1280, conf=0.25, retina_masks=True, verbose=False)[0]
    h, w = img.shape[:2]
    veh = np.zeros((h, w), np.uint8); per = np.zeros((h, w), np.uint8)
    if r.masks is not None:
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            mm = (m > 0.5).astype(np.uint8)
            if mm.shape != (h, w):
                mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
            if c in VEH: veh |= mm
            elif c in PER: per |= mm
    return veh, per

def build_mask(img, veh=None, per=None, feather=True):
    if veh is None or per is None:
        veh, per = yolo_masks(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    core  = ((H >= 5) & (H <= 22) & (S >= 185) & (V >= 45)).astype(np.uint8)
    aggro = ((H >= 3) & (H <= 28) & (S >= 55) & (V >= 28)).astype(np.uint8)

    # protect the person (dilate to cover hair/skin edges)
    per_dil = cv2.dilate(per, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), 1)
    aggro &= (per_dil == 0)
    core  &= (per_dil == 0)

    # keep aggro components that touch the vivid core or the detected vehicle
    anchor = ((core > 0) | (veh > 0)).astype(np.uint8)
    n, labels = cv2.connectedComponents(aggro, connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(labels[anchor > 0])] = True
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    mask |= core  # always include vivid paint

    # clean
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # re-protect person after close (close must never grow onto skin)
    mask &= (per_dil == 0)
    mask = (mask * 255).astype(np.uint8)
    if feather:
        mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
    return mask

if __name__ == "__main__":
    from carcolor_recolor import recolor
    for fp in ["carcolor_frames/f_001.png", "carcolor_frames/f_006.png", "carcolor_frames/f_011.png"]:
        img = cv2.imread(fp)
        veh, per = yolo_masks(img)
        mask = build_mask(img, veh, per, feather=True)
        ov = img.copy(); ov[mask > 127] = (255, 0, 255)
        cv2.imwrite(fp.replace("carcolor_frames/","carcolor_frames/seg2_"),
                    cv2.addWeighted(img, 0.45, ov, 0.55, 0))
        for name, hue in [("blue",115), ("red",178)]:
            out = recolor(img, hue, 1.0, mask=mask)
            cv2.imwrite(fp.replace("carcolor_frames/", f"carcolor_frames/seg2_{name}_"), out)
        print(f"{fp}: mask {100*(mask>127).mean():.1f}%")
