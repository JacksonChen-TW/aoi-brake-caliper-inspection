# V4.17 — offline lighting and quality-control evaluation

These tools require PNG crops and binary masks named identically, a CSV with image,reference,hold columns and a local DINOv2-small safetensors folder. Use reviewed OK references from separate physical parts. Set hold to 1 for uncertain views, 0 otherwise. Never infer a part ID or ground truth from a filename. Use the existing DINO environment with NumPy, OpenCV, Pillow, PyTorch and transformers. Run from repository root.

    python experiments/offline_batch.py crops masks pairs.csv output /path/to/dinov2-small
    python experiments/light_stress.py crops masks output/windows/locations.csv stress.csv

Each output directory must be new. This is an offline analysis workflow, not an automatic release system. It expects prepared crops, masks and fixed pairs, not raw HEIC files. Optional view ranking is documented in view_bank.md. No training or model download is performed. File byte checks do not detect different views of the same physical part.

**Outputs**

- AOI_QC.html embeds crops and no predictions. Open locally and save the JSON before closing. Assign the same part identifier and split to every view from one piece. Use cal for development, train for references and test only for unseen parts. Label visible condition per view. For NG mark every visible defect center. REVIEW and blank annotations stay out of labeled metrics.
- windows/locations.csv uses the frozen V4.14 original-color 518/770 candidate windows. structure/ adds V4.15 visual checks where available. V4.16 is experimental and disabled.
- lighting/predictions.csv is a separate fixed 518 experiment. For each query and its reference, keep geometry fixed and compare raw RGB, CLAHE on grayscale (clip 2, grid 8x8) and single-scale log Retinex (sigma 24, offset 8, center 114, gain 70). Add the change in luminance to every RGB channel with clipping. The score averages the largest 1% of valid interpolated local cosine distances. Peaks use padded 518 coordinates. This score is not a defect probability. Do not reuse thresholds from other pipelines.
- The stress script applies two opposing linear brightness ramps from 0.55 to 1.25, additive Gaussian noise with standard deviation 2, and bright and dark line probes of ±18 levels (2 by 21 pixels clipped to mask) on separate copies. Report mean absolute grayscale changes per window, or per probe pixel for lines. Synthetic changes test sensitivity, not real defect detection.

**Evaluation**

    python experiments/qc_metrics.py AOI_QC.json output/windows/locations.csv output/lighting/predictions.csv --subset cal
    python experiments/thresholds.py AOI_QC.json output/windows/locations.csv output/lighting/predictions.csv sweep.csv --method raw
    python experiments/qc_metrics.py AOI_QC.json output/windows/locations.csv output/lighting/predictions.csv --subset test --method raw --threshold FIXED_VALUE

Choose the method and threshold on calibration data under a documented QC tradeoff before seeing test results. Use a new held-out batch for final confirmation. The sweep requires both classes. Reuse the same manifest or keep a separate external part registry for disjoint batches. A score at or above the fixed threshold predicts NG. Manual holds, low coverage and poor overlap are counted separately. If a denominator is missing the metric is null. No part-level quality claim is made.

Top-1 and top-3 count NG views with any annotated center inside a frozen V4.14 window. Point coverage counts annotated centers individually. These metrics do not change with the 518 classification method. Check the number of unconfirmed and manual views alongside any metric. Do not interpret an all-NG set as a measure of false alarms or overall accuracy.
