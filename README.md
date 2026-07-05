<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:7C5CFF,100:B69CFF&height=170&section=header&text=CAR-RECOLOR-PIPELINE&fontColor=ffffff&fontSize=42&desc=Recolor%20a%20vehicle%20in%20any%20video%20%E2%80%94%20lighting%20and%20reflections%20stay%20intact&descAlignY=62&descSize=14&animation=fadeIn" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/dyntr">
    <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&size=18&pause=1000&color=7C5CFF&center=true&vCenter=true&width=680&lines=YOLOv8+segmentation+%2B+HSV+hue-shift+recoloring;Preserves+highlights%2C+reflections+and+shadows+on+the+paint" alt="typing"/>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/YOLOv8-Ultralytics-111F68?style=flat-square"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/FFmpeg-007808?style=flat-square&logo=ffmpeg&logoColor=white"/>
  <img src="https://img.shields.io/badge/status-complete-3FB950?style=flat-square"/>
</p>

## Overview

A command-line video pipeline that recolors a single vehicle in a video to any target color while leaving the driver/passenger and the rest of the scene completely untouched. Each frame is segmented with YOLOv8x-seg to separate the car body from any person in shot, then only the hue channel of the painted surfaces is shifted in HSV space — saturation and value are left alone, so highlights, reflections, and shadows on the paint stay physically consistent instead of looking like a flat color overlay. A two-pass compositing step with temporal mask smoothing removes flicker and color halos around the subject, and a dedicated QA scan checks every output frame for bleed or leftover paint before the sequence is re-encoded to video.

## ✦ Features

- **YOLOv8x-seg vehicle + person segmentation**, cached to disk once per source video so re-rendering a different target color later takes seconds, not minutes
- **Hue-only HSV recoloring** — saturation and value are preserved, so factory-paint highlights, reflections, and gradients survive the color change instead of being flattened
- **Skin-vs-paint disambiguation**: since skin tone and orange paint share a similar hue range, a YCrCb chrominance detector plus a saturation threshold separates the two reliably
- **Connected-component mask growth** anchored to the vivid paint core, with enclosed regions (glass, cowl, interior seen through the body) filled in so paint reflections recolor too
- **Two-pass compositing** (`passA` / `passB`): the paint mask is averaged over a 3-frame window since the car body is static, while the person mask stays per-frame so it tracks motion without ghosting
- **Repaint-then-restore-person technique**: the entire paint region is recolored first (no cutout hole for the person), then the original, unmodified person pixels are stamped back on top — this removes the color halo that a naive hole-cut mask would leave around the subject
- **Exhaustive per-frame QA scan** (`qa_scan.py`) flags any frame with color bleed onto the person or residual leftover paint before final encode
- Any OpenCV hue (0–180) can be targeted, so the same cached masks can produce multiple color variants of the same clip

## 🛠 Built with

Python 3 · OpenCV (`cv2`) · Ultralytics YOLOv8 (`yolov8x-seg`) · NumPy · FFmpeg (frame extraction, H.265 re-encode)

## 🧭 How it works

Frames are extracted losslessly from the source video with `ffmpeg`. YOLOv8x-seg then runs once per frame to detect the vehicle (car/bus/truck classes) and any person, and the resulting masks are cached so later steps and re-runs don't repeat the (slow, CPU-only) detection pass. From those masks, a paint alpha mask is built with HSV thresholds anchored to the vivid paint core via connected-component analysis, with enclosed holes (glass, cowl, interior trim) filled in so reflections seen through the body are included. A separate person matte is built the same way but guarded against skin using YCrCb chrominance, since skin and orange paint occupy overlapping hue ranges and can only be told apart by saturation. In the compositing pass, the paint mask is temporally smoothed across a 3-frame window (the car doesn't move), the hue of the masked paint is reset to the target color while saturation/value are left untouched, and the original person is stamped back on top to eliminate halo artifacts at the mask edges. A QA scan then checks every frame for residual orange or bleed before the frames are re-encoded into the final video with the original audio track.

```mermaid
flowchart LR
  A[Input video] --> B[Extract frames with ffmpeg]
  B --> C[Segment vehicle and person with YOLOv8x-seg]
  C --> D[Build HSV paint mask]
  C --> E[Build skin-guarded person matte]
  D --> F[Smooth paint mask over 3 frames]
  F --> G[Shift hue only in HSV space]
  E --> H[Composite and restore original person]
  G --> H
  H --> I[QA scan for bleed and leftover paint]
  I --> J[Re-encode video with ffmpeg, original audio]
```

## 📦 Getting started

```bash
pip3 install ultralytics opencv-python numpy   # + ffmpeg via Homebrew

# 1) extract frames losslessly (ffmpeg applies any rotation metadata automatically)
ffmpeg -v error -i input.mp4 -vsync 0 frames_in/%04d.png

# 2) cache YOLOv8-seg vehicle + person masks per frame (slow, run once per video)
python3 batch_yolo.py

# 3) build paint + person masks (pass A), then recolor to a target hue (pass B)
python3 composite_v2.py passA
python3 composite_v2.py passB <hue_0-180> out_<name>

# 4) optional: scan every output frame for bleed / leftover paint
python3 qa_scan.py

# 5) re-encode with the original audio track
ffmpeg -y -framerate <fps> -i out_<name>/%04d.png -i input.mp4 \
  -map 0:v:0 -map 1:a:0 -c:v libx265 -crf 16 -preset slow -pix_fmt yuv420p \
  -tag:v hvc1 -c:a copy -movflags +faststart output.mp4
```

Once `frames_in/`, the cached masks, and `yolov8x-seg.pt` exist, rendering another color only requires re-running `passB` with a new hue — no re-detection needed. Runs on CPU; YOLOv8x-seg inference is roughly 2 seconds per frame.

## 🚀 Status

Complete and reusable as a command-line pipeline — validated end-to-end on real footage, not under active development as a maintained package.

---
<p align="center">
  <sub>Part of <a href="https://github.com/dyntr">Patrick Dyntr's</a> portfolio · Built by <a href="https://github.com/dyntr">@dyntr</a></sub>
</p>
