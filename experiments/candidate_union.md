# V5.7 — equal-budget candidate union

After the V5.6 steps in tiles.md, use the existing maps without retraining.

    python experiments/candidate_union.py results5 tiled original57
    python experiments/candidate_union.py probes_out tiledH horizontal57 --manifest probe5/probes.csv
    python experiments/candidate_union.py vertical_out tiledV vertical57 --manifest vertical/probes.csv

Methods are whole-image L12, tiles, equal normalized map mix and candidate union. Each list has up to six positive peaks. Use a 36-pixel half-width on the 518 canvas and reject centers within 72 pixels on both axes of an existing center. The union preserves the first three whole-image peaks. Append distinct tiled candidates from its first six in order, then unused whole-image candidates, extending the whole-image reserve to rank 12 only when needed. Do not invent extra boxes when there are too few distinct locations. Keep prior holds and flag short lists.

windows.csv records rank, center and original source rank. results.csv has a blank first_hit for unmodified crops, zero for a miss and otherwise the first rank covering the synthetic line center. Compare equal budgets K=3 through 6 by counting 0 < first_hit <= K. Check counts before comparing and report held views separately. Repeated synthetic probes measure localization sensitivity, not factory recall, precision or defect classification. This is an offline experiment, not a production default.
