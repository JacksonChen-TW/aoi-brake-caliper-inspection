# V4.16 — experimental reference alignment

    python experiments/refine_view.py crops masks v415/review.csv v416

Use the V4.15 environment and original review.csv with identical reconstructed crops and masks. Output panels show query, V4.15 reference and experimental reference. The query and upstream rankings stay unchanged. This experiment does not feed automatic quality decisions.

On the 518 canvas, start at the V4.15 displacement. Match Sobel magnitudes outside the central half-width square. Rotate the reference around the baseline window center by 0, ±4 or ±8 degrees, scale by 0.94, 1 or 1.06, then search ±6 pixels. Positive shift_x or shift_y samples farther right or down in the transformed reference. Require outer correlation ≥0.35 and gain ≥0.04, common foreground ≥60% and coverage loss ≤1 percentage point. View and light holds block changes. All previous warnings remain in action.

In alignment.csv, refined means an experimental candidate only. Compare center_old with center_used separately. Blank means insufficient variation or pixels. The center was excluded from this incremental fit but was used by the baseline. Neither correlation nor the optimized outer score measures actual defect recall. Reference interpolation can change apparent textures. Keep V4.15 as default pending independent landmarks and QC annotations.
