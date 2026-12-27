# AOI Brake Caliper Inspection

Automated optical inspection for brake calipers: segment the part,
normalise illumination, classify OK / NG, and route uncertain parts to a
human instead of risking a missed defect.

## Pipeline

1. **Segmentation** — SAM2 removes the background so the classifier only
   sees the caliper body (`foreground_mask` / `apply_mask`).
2. **Lab CLAHE** — contrast-limited adaptive histogram equalisation on the
   CIE Lab L channel evens out lighting across the metal surface while
   preserving colour ratios (`clahe_l_channel`).
3. **HSV filter** — cuts specular highlights and residual background
   outside the acceptance band (`hsv_filter`).
4. **Classification** — YOLO11s-cls (V2) emits p(NG) per part.
5. **Threshold policy** — three zones instead of a hard cut
   (`decision.py`): reject when p(NG) >= tau, auto-pass only when the OK
   confidence is high, otherwise send the part to operator review.
6. **Anomaly heatmap** — a parallel DINOv2 patch-feature track scores each
   patch against known-good references and highlights suspicious regions
   for the operator (`heatmap.py`).

## Results (V2)

| Metric | Value |
|---|---|
| Validation accuracy | 100% |
| Test accuracy | 75% |
| Inference time | 5.77 ms / image |
| NG escape at tau = 0.5 | 0 |
| OK auto-pass at tau = 0.5 | 20% (rest routed to review) |

The tau = 0.5 operating point trades auto-pass rate for zero escapes:
confidence calibration, not raw accuracy, is what makes the line safe.

## Run

```bash
python3 main.py                                  # demo on synthetic data
python3 -m unittest discover -s tests -v         # tests
```

Pure Python standard library; no installation needed. The production
dataset and model weights are private under industry NDA — `synthetic.py`
generates deterministic stand-in images and score samples at the same
operating point so the full pipeline can be exercised end to end.

## Layout

```
src/aoi/preprocess.py   mask, Lab CLAHE, HSV filter
src/aoi/decision.py     tau threshold policy (reject / review / auto-pass)
src/aoi/metrics.py      confusion, escape & auto-pass rates, AUROC, latency
src/aoi/heatmap.py      patch-feature anomaly heatmap
src/aoi/synthetic.py    synthetic caliper images and score samples
tests/test_aoi.py
main.py                 demo
```

## Figures

![V2 preprocessing preview](images/v2-preprocessing-preview.png)

![V2 DINOv2 heatmaps](images/v2-dinov2-heatmaps.png)

![V1 vs V2 comparison](images/v1-vs-v2-comparison.png)

