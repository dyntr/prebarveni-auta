#!/usr/bin/env python3
"""Robust car-paint mask.

Key idea: the car is the dominant connected mass of vivid orange. We take the
vivid core, keep only large connected components (drops belt/skin specks),
fill internal holes (cowl, panel gaps), then grow a limited rim into adjacent
shadowed paint. Skin/belt that are small and separate from the car are excluded.
"""
import cv2
import numpy as np

def _orange_core(hsv):
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((H >= 5) & (H <= 22) & (S >= 190) & (V >= 45)).astype(np.uint8)

def _orange_loose(hsv):
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((H >= 3) & (H <= 26) & (S >= 70) & (V >= 30)).astype(np.uint8)

def build_mask(img, feather=True, debug=False):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    core = _orange_core(hsv)
    loose = _orange_loose(hsv)

    # de-speckle the core, then keep only large connected components (= the car).
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    keep = np.zeros(core.shape, np.uint8)
    sizes = []
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        amax = areas.max()
        thr = max(2000, int(amax * 0.02))
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            sizes.append(a)
            if a >= thr:
                keep[labels == i] = 1

    # fill internal holes (cowl triangle, gold streaks, panel lines)
    core_filled = cv2.morphologyEx(keep, cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    # limited-reach growth into the shadowed-paint rim around the car
    core_dil = cv2.dilate(core_filled,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), 1)
    mask = ((core_filled | (loose & core_dil)) > 0).astype(np.uint8)

    # clean up
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = (mask * 255).astype(np.uint8)
    if feather:
        mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
    if debug:
        return mask, sorted(sizes, reverse=True)[:8]
    return mask

if __name__ == "__main__":
    for fp in ["carcolor_frames/f_001.png", "carcolor_frames/f_006.png", "carcolor_frames/f_011.png"]:
        img = cv2.imread(fp)
        mask, sizes = build_mask(img, feather=False, debug=True)
        overlay = img.copy()
        overlay[mask > 127] = (255, 0, 255)
        blend = cv2.addWeighted(img, 0.45, overlay, 0.55, 0)
        out = fp.replace("carcolor_frames/", "carcolor_frames/grown_")
        cv2.imwrite(out, blend)
        print(f"{fp}: mask {100*(mask>127).mean():.1f}%  top-comp-areas={sizes}  -> {out}")
