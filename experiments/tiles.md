# V5.6 — overlapping local DINOv2

Experimental localization only. Reuse the V5.3 and V5.4 original maps, probe inputs and reference identities (see layers.md and dual_branch.md). The original and probe crops must have identical geometry and binary masks. Supply exactly the same pairs CSV used for the original features. No changes to the default inspection pipeline.

    python experiments/tile_bank.py crops masks tiles56 dinov2-small
    python experiments/tile_maps.py tiles56 masks pairs.csv tiled
    python experiments/tile_bank.py probe5/images probe5/masks th56 dinov2-small
    python experiments/tile_maps.py tiles56 masks probe5/probes.csv tiledH --queries th56
    python experiments/tile_compare.py results5 tiled probes_out tiledH probe5/probes.csv horizontal56.csv
    python experiments/tile_bank.py vertical/images vertical/masks tv56 dinov2-small
    python experiments/tile_maps.py tiles56 masks vertical/probes.csv tiledV --queries tv56
    python experiments/tile_compare.py results5 tiled vertical_out tiledV vertical/probes.csv vertical56.csv --vertical

The local model directory must contain the same frozen DINOv2-small weights. Run from repository root with the offline DINO dependencies. Use new output paths. The input layout assumes landscape crops up to aspect ratio 0.68 (height / width). Preserve the aspect ratio and center on 700 × 476. Extract two 420 × 476 windows with stride 280; each yields 30 × 34 patch tokens. This samples the long axis at 50 rather than 37 patches. It cannot recover information lost to clipping, compression or prior cropping.

Map patch centers back to the 518 coordinate system. Keep V5.3 registration and the same 56-pixel local cosine matching radius. Both reference tiles contribute candidate tokens, including alternate contexts at the overlap. Score each query tile separately. Cross-fade the distances linearly over ten patch columns; normalize interpolated maps by matched support. The support mask is evaluated separately at each grid resolution. The 50/50 variant uses V5.4 foreground normalization on shared support. It is an exploratory localization comparator. No thresholds are transferred across methods.

The two CSVs repeat unperturbed rows. Join by image and method, using the nonempty probe metrics only. Keep all face-review flags. Exposure shifts, percentile gains and hits follow V5.4. For seam checks compare overlap_top5 (proportion of high responses in the central overlap) against overlap_area (proportion of foreground there) and the 518 baseline. This diagnostic cannot prove the absence of seam artifacts. The design changes both effective resolution and context, so it cannot isolate tiling alone. Do not interpret probe hits as true defect recall.
