# V4.13 — review reference views

Run with existing DINO dependencies, binary masks and cropped RGB inputs.

    python experiments/view_bank.py crops masks pairs.csv bank.csv rank.csv --offline --model /path/to/dinov2-small

Supply pairs.csv with image,reference,hold columns (1 = unresolved prior concern, 0 = no prior concern). Supply bank.csv with a reference column listing unique QC-approved good images, including all original references. The independent bank can include additional views without adding queries. Names refer to corresponding files in both directories. Keep physical parts disjoint across reference and validation sets. For production, separate part variants and camera stations before ranking.

The output has one row per query and reference. Registration uses silhouettes at 518. Each foreground token looks up its best nonnegative cosine similarity within 56 normalized pixels. Average both directions including zeros for missing matches. Rank by 50% registered IoU and 25% similarity at each of 518 and 770. Margin = first minus second. Scores are not probabilities.

An IoU below .75, margin below .03 or disagreement with either feature winner triggers uncertain. review_change suggests checking a different reference. review_prior preserves an earlier hold. retain indicates no ranking warning. No state clears a prior hold, changes a pair, or decides part quality. Thresholds and weights are exploratory. Verify using independent view labels before deployment. Adding multiple similar examples per view can reduce margins, so use one representative per view for this baseline.
