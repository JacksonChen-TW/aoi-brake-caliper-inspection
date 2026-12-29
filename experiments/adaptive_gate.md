# V5.5 — spatial gating experiment

Follow dual_branch.md through generation of the V5.3 maps for both orientations. Use the same input crops and fresh CSV destinations.

    python experiments/adaptive_gate.py results5 crops probes_out probe5 horizontal_gate.csv
    python experiments/adaptive_gate.py results5 crops vertical_out vertical vertical_gate.csv --vertical

The two CSV files contain identical unperturbed predictions. Merge by image and use probe metrics only from the matching round. Blank fields mean untested. Retain prior view warnings.

This is a fixed heuristic without training. On the 518 canvas, use foreground-normalized Gaussian averaging (sigma 6) to estimate local grayscale standard deviation divided by 35 and clipped to [0,1]. Glare is a proxy using luminance above 200 ramping to 245, averaged, tripled and clipped. Agreement is exp(-abs(u-v)) for V5.4 normalized Layer 12 and attention maps. It is not calibrated confidence. Smooth the foreground weight after clipping 0.55 + 0.25 texture - 0.35 glare + 0.15 (agreement - 0.5) to [0.2, 0.9]. The other branch receives the remaining weight. Probe weights are recomputed on each input without seeing line coordinates. Weight percentiles in the output refer to the unmodified crop.

The peak, shift, percentile and hit definitions are identical to V5.4. This is a localization experiment, not a classifier or a deployment default. Repeated use of developmental probes is not independent validation. Verify on new physical parts and blinded QC labels.
