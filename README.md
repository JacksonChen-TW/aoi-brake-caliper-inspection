# AOI Brake Caliper Inspection

Automated optical inspection (AOI) for brake-caliper surface defects, combining segmentation, contrast enhancement, and classification.

## Pipeline

1. **SAM 2** — segment the caliper region of interest
2. **CLAHE** — contrast-limited adaptive histogram equalization to enhance defect visibility
3. **YOLO11s-cls** — classify the part as OK / NG

## Result

- At decision threshold **τ = 0.5**: **zero NG escape** (no defective part passed inspection)

## Tech Stack

- Python, PyTorch
- SAM 2, YOLO11s-cls (Ultralytics), OpenCV (CLAHE)

## More

Project write-up, photos, and demos: https://jackson3231.github.io

> Source code will be added after cleanup.
