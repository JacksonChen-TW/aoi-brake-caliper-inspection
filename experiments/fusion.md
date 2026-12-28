# V4.12 — multiscale review

Run from repo root using the DINO environment and existing crops and binary masks.

    python experiments/fusion.py crops masks pairs.csv review412 --offline --model /path/to/dinov2-small

Use image,reference,hold CSV columns. Use hold=1 for unresolved prior matches, 0 otherwise (omitting the column assumes no prior holds). Include every intended reference in at least one pair. Use distinct files for references and queries. Output directory must be new.

Panels show masked input, geometric mean of 518 and 770 local distances, then the same map with exploratory penalties. Both maps require shared support (interpolated valid weight ≥0.5 per scale). The search radius is 56 in 518 coordinates. Yellow circles mark maxima in padded 518 coordinates (x right, y down). Shift is distance divided by 518. The adjusted map multiplies distances within 7 pixels of a mask boundary by 0.8 and near bright pixels by 0.7 (≥5% of a 15×15 window with all RGB channels ≥240). Inspect both maps for real edge defects. A bright patch is only a glare proxy.

fusion.csv ranks all candidate silhouettes by registered IoU. Margin is best minus second best. Maps always use the supplied reference. A prior hold, different winner, margin below .03, IoU below .75, minimum token coverage below .90 or missing peak flags the row for review. No automatic pass/fail decision. These thresholds require calibration with independent QC labels.
