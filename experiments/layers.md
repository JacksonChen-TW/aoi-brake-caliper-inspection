# V5.0–5.3 frozen DINOv2 ablations

Use the same crops, masks and fixed image,reference,hold CSV as V4.17 with a local DINOv2-small folder. Run from the repository root with the existing offline environment. All output paths must be new.

    python experiments/layer_bank.py crops masks bank5 dinov2-small
    python experiments/layer_compare.py bank5 pairs.csv results5
    python experiments/layer_probe.py crops masks pairs.csv probe5
    python experiments/layer_bank.py probe5/images probe5/masks probe5/features dinov2-small
    python experiments/layer_compare.py bank5 probe5/probes.csv probes_out --queries probe5/features
    python experiments/layer_metrics.py results5 probes_out probe5/probes.csv response5.csv

The fixed 518 canvas and 56-pixel local search follow V4.17. Apply the frozen output layer norm to block 3, 6 and 9 states. Use final normalized output for layer 12. Drop CLS and unit normalize each patch per layer. Scores average the top 1% of matched foreground pixels.

- L3, L6, L9, L12 use nearest-reference cosine distances.
- equal averages per-layer positive robust z scores (median, MAD × 1.4826 with 0.01 floor, clipped to 8).
- adaptive normalizes inverse mean absolute disagreement from the layer median plus a 0.25 stabilizer. This is an image-specific heuristic. w3 through w12 in scores.csv are diagnostics for adaptive and attention only.
- attention uses query tokens against local OK keys and values, softmax cosine temperature 0.05, and cosine distance to the weighted context. Reuse adaptive weights from hard matches. No learned projection or fine-tuning.

Fusion scores are relative within each image. Do not compare score magnitudes across methods or reuse classification thresholds. A flat map has no meaningful maximum. Keep all prior view holds. 

The stress test takes up to three queries per reference, prioritizing non-held views then filenames. Apply a horizontal brightness ramp (0.55–1.25, alternating direction) and repeat with a horizontal 41×3 pixel line (±32 levels before ramp) inside the mask. Compare peak travel divided by 518 and percentile change of the mean response within a 29×15 canvas region centered at the line, relative to foreground pixels. Ties count half. Positive gain means increased local prominence, not detection. Synthetic probes are neither real QC labels nor independent validation. Evaluate on fresh parts before deployment.
