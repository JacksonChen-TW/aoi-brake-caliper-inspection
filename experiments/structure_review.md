# V4.15 — structure review experiment

Run after local_review.py with its unmodified, grouped locations.csv.

    python experiments/structure_review.py crops masks v414/locations.csv v415

The output pairs show query on the left and the locally matched, warped reference on the right. Coordinates x/y are input crop pixels. dx/dy are offsets on the 518 canvas. Black padding may appear beyond the image. A match may be wrong even if the pair looks similar.

Compare clipped Sobel magnitudes inside eroded masks by normalized correlation within ±24 pixels of silhouette alignment. The gap compares the best match to the best outside a six-pixel square radius. A similar row requires correlation ≥0.60, gap ≥0.08 and shared foreground ≥60% of the window. View holds, low silhouette IoU, near-white risk, marked edges and search-limit matches prevent discounting. The first applicable warning is reported. Bright areas are flagged for lighting review, not labeled as glare.

Only similar rows receive a 20% review score discount. The initial score is reconstructed from rounded heat and texture fields. All original windows and ranks remain available. Scores are exploratory and uncalibrated. Structural similarity alone cannot distinguish holes, plastic, seams, reflections or real defects. Compare independent QC labels before changing operational decisions.
