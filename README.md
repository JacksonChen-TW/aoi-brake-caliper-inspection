# AOI Brake-Caliper Inspection

Automated optical inspection (AOI) for brake-caliper defect detection, built
for an industry partner's production line. The design goal is **zero NG
escapes**: a defective part must never auto-pass, even at the cost of sending
more good parts to operator review.

![V2 preprocessing preview](images/v2-preprocessing-preview.png)

![V2 DINOv2 heatmaps](images/v2-dinov2-heatmaps.png)

![V1 vs V2 comparison](images/v1-vs-v2-comparison.png)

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
| --- | --- |
| Validation accuracy | 100% |
| Test accuracy | 75% |
| Inference time | 5.77 ms / image |
| NG escape at tau = 0.5 | 0 |
| OK auto-pass at tau = 0.5 | 20% (rest routed to review) |

> **指標口徑（measurement scope）**：上表為 V2 模型在產業合作方私有生產資料上的原始報告結果；生產資料集與模型權重受 NDA 保護、未公開，validation / test 切分樣本數與推論硬體未在此揭露，因此這些數字無法由本儲存庫重現。本儲存庫的合成 demo（`synthetic.py`）僅用於驗證 pipeline 與門檻策略邏輯，不產生上表指標；閱讀時請將 validation 100% 與 test 75% 視為同一私有資料口徑下的對照，而非公開 benchmark 成績。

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
