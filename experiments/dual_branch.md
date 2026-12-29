# V5.4 — Layer 12 and local cross-attention

Complete the V5.3 steps in layers.md first. Use the same frozen feature maps. No new model training or automatic quality decisions.

    python experiments/dual_branch.py results5 probes_out probe5/probes.csv horizontal.csv
    python experiments/layer_probe.py crops masks pairs.csv vertical --vertical
    python experiments/layer_bank.py vertical/images vertical/masks vertical/features dinov2-small
    python experiments/layer_compare.py bank5 vertical/probes.csv vertical_out --queries vertical/features
    python experiments/dual_branch.py results5 vertical_out vertical/probes.csv vertical.csv --vertical

Rows retain every original query, including held views. Empty probe fields mean the query was not perturbed in that round. Do not count those rows as misses. Match outputs on image and method. Keep the two rounds separate when interpreting the results because view composition and orientation both change.

Layer 12 nearest-neighbor distance and V5.3 local cross-attention share the same encoder and foreground support. The latter already includes layer 12. Subtract each map's foreground median, divide by the distance from the median to the 99th percentile and combine using 25%, 50% or 75% Layer 12 weight. Use the maximum instead of the 99th percentile if the denominator is zero. A constant map contributes zero. Preserve the original single-branch outputs as controls. Fusion is for ranking positions within an image only.

The first round reuses the horizontal line probes. The second round uses all remaining non-held filenames with a vertical brightness ramp and vertical 3 by 41 line, with the percentile window transposed. The tests do not guarantee independent physical parts. On the 518 canvas, a peak is a hit if the synthetic line center is within 36 pixels on both axes. Suppress centers within 72 pixels on both axes before choosing each next peak. Count at most three positive peaks. These are experimental windows, separate from V4.14. Compare light_shift to 0.10 and read gain as the change in percentile points, not accuracy. Verify on actual QC labels before use.
