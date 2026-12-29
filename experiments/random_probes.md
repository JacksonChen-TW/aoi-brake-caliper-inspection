# V5.9 — randomized positions and matched baselines

Use the same frozen DINOv2-small weights and V5.3 whole-image maps, V5.6 tile maps and reference tile features. Start with aligned PNG crops, their masks and a CSV containing image,reference,hold. Run from repository root with existing offline dependencies. Use fresh paths. If interrupted, whole-image inference can resume only for the same manifest, source files and frozen weights.

    python experiments/random_probes.py crops masks pairs.csv synth59
    python experiments/random_probes.py crops masks pairs.csv synth59 --model dinov2-small --output maps59
    python experiments/random_tiles.py synth59 masks tiles56 tiles59 dinov2-small
    python experiments/random_metrics.py synth59 maps59 results5 tiled metrics59.csv --tiled tiles59

Omit --tiled to report whole-image only. The optional tile subset is fixed by source order, size and contrast, never by predictions. For each source, one class is selected per radius/contrast cell in a cyclic pattern, for four injections per source. With 25 sources, this gives 20 cases per class. Only compare methods on rows marked paired_subset=1.

### Design

Select 25 eligible image names by seeded round-robin across reference views. The seed is 590. Exclude prior holds. Use each combination of 5 V5.8 proxies, support radii 10 and 24, and contrasts 20 and 50 once per image. Angles are uniform on [0,2π). The defect is applied to a fresh copy of the crop each time. Sampling excludes borders, mask boundaries, and center gray levels outside 8–247. Within one source all centers must be separated by at least 24 pixels. Separate cases may have overlapping supports. The 13×13 mean gray levels are stratified within the eligible foreground. Mid is the 20th to 70th percentiles, bright is at or above the 80th. Alternate assignments across sources and conditions. Bright is not verified glare.

### Interpretation

Candidate selection follows V5.7. Before and after ranks are one-based, with zero for no hit in six. The injection center must fall within ±36 px on both axes on the padded 518 canvas. New-hit rate is the count of new hits divided by previously uncovered locations, not all cases. Also count lost hits. Distances are Euclidean distances to the nearest selected center. Percentile change uses the actual modified pixels as in V5.8. Candidate union has no scalar heatmap. Added off-target centers are outside the ±36 px target square and farther than 36 px in Chebyshev distance from every prior center. This is candidate movement, not a false-positive rate.

These are reconstructed development crops with unknown initial condition. Repeated views may show the same physical object. The design does not measure production accuracy, minimum defect size or true glare effects. Physical scale, real OK/NG decisions, part identity and independent QC labels are required for external validation.

### Compact local archive

The optional experiments/probe_archive.py stores common crops, masks and 65×65 changed patches. Restore from a trusted extracted archive with Python and Pillow using the command below. It recreates images, targets, masks and cases.csv. Filename order and pixel values, rather than encoded PNG bytes, define equivalence.

    python experiments/probe_archive.py . restored

For a reproducible summary across window budgets 1–6, run the following command. The paired scope requires the same intervention IDs across methods.

    python experiments/probe_summary.py metrics59.csv summary59.csv
