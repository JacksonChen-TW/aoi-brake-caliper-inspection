# V5.8 — matched synthetic appearance probes

Use the frozen V5.3 and V5.6 assets. Required inputs are the same PNG crops and masks, fixed image/reference/hold manifest, original whole-image maps, original tile maps, tile reference features and local DINOv2-small directory. Run from the repository root with the existing offline environment, using new output paths.

    python experiments/synthetic_defects.py crops masks pairs.csv synth58
    python experiments/synthetic_infer.py synth58 crops masks tiles56 maps58 dinov2-small
    python experiments/synthetic_metrics.py synth58 maps58 results5 tiled metrics58.csv

## Design

Select the lexicographically first non-held query per reference. A seeded midtone interior location is fixed for every condition on that image. Source crops can contain real anomalies. Each condition changes only one local region. Actual changed pixels are saved separately in targets, while masks contains the unchanged part silhouette. The parameter grid covers five visual proxies, two support radii (10 and 24 source pixels), and two nominal RGB contrast levels (20 and 50). Pixel values are clipped to the display range. These are not measurements of physical diameter, defect severity or depth.

- scratch: narrow, curved bright line
- dent: smooth opposing light and shadow lobes
- pit: dark center with thin bright rim
- coating: irregular bright patch with uneven reflectance
- stain: diffuse colored attenuation

## Evaluation

Recompute DINO maps using the original registration, local search radius and model weights, without synthetic training. Compare whole L12, overlapping tiles, equal normalized map fusion and candidate union on the identical 518 canvas. Use the V5.7 window rules. The first rank covering the injection center is recorded before and after, with zero for no hit within six. Before and after counts expose incomplete candidate lists.

For budget K, a new hit requires before_rank = 0 or before_rank > K, and 1 <= after_rank <= K. A retained hit does not prove a response to the injected signal. Record lost hits too. The percentile of the mean heat over projected changed pixels is measured relative to valid foreground pixels, with half weight for ties. Positive gain means the location rose in relative prominence. This metric is undefined for the candidate union, which has no scalar heatmap.

Locations are repeated across conditions. Report matched changes by source and class, not binomial confidence intervals treating each probe as a separate workpiece. These developmental probes cannot establish production accuracy, real defect recall, false alarms, a minimum detectable size or calibrated thresholds. Use fresh QC-labeled parts for those claims.
