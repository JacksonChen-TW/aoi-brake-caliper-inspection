# AOI Brake-Caliper Inspection

Automated optical inspection (AOI) for brake-caliper defect detection, built
for an industry partner's production line. The design goal is **zero NG
escapes**: a defective part must never auto-pass, even at the cost of sending
more good parts to operator review.

![V2 preprocessing preview](images/v2-preprocessing-preview.png)

![V2 DINOv2 heatmaps](images/v2-dinov2-heatmaps.png)

![V1 vs V2 comparison](images/v1-vs-v2-comparison.png)

## Pipeline

1. **Segmentation** — SAM2 removes the background so the classifier only
   sees the caliper body (`foreground_mask` / `apply_mask`).
2. **Lab CLAHE** — contrast-limited adaptive histogram equalisation on the
   CIE Lab L channel evens out lighting across the metal surface while
   preserving colour ratios (`clahe_l_channel`).
3. **HSV filter** — cuts specular highlights and residual background
   outside the acceptance band (`hsv_filter`).
4. **Classification** — YOLO11s-cls (V2) emits p(NG) per part.
5. **Threshold policy** — three zones instead of a hard cut
   (`decision.py`): reject when p(NG) >= tau, auto-pass only when the OK
   confidence is high, otherwise send the part to operator review.
6. **Anomaly heatmap** — a parallel DINOv2 patch-feature track scores each
   patch against known-good references and highlights suspicious regions
   for the operator (`heatmap.py`).

## Results (V2)

| Metric | Value |
| --- | --- |
| Validation accuracy | 100% |
| Test accuracy | 75% |
| Inference time | 5.77 ms / image |
| NG escape at tau = 0.5 | 0 |
| OK auto-pass at tau = 0.5 | 20% (rest routed to review) |

> **指標口徑（measurement scope）**：上表為 V2 模型在產業合作方私有生產資料上的原始報告結果；生產資料集與模型權重受 NDA 保護、未公開，validation / test 切分樣本數與推論硬體未在此揭露，因此這些數字無法由本儲存庫重現。本儲存庫的合成 demo（`synthetic.py`）僅用於驗證 pipeline 與門檻策略邏輯，不產生上表指標；閱讀時請將 validation 100% 與 test 75% 視為同一私有資料口徑下的對照，而非公開 benchmark 成績。

The tau = 0.5 operating point trades auto-pass rate for zero escapes:
confidence calibration, not raw accuracy, is what makes the line safe.

## Run

```bash
python3 main.py                                  # demo on synthetic data
python3 -m unittest discover -s tests -v         # tests
```

The synthetic demo uses only the Python standard library. The production
dataset and model weights are private under industry NDA — `synthetic.py`
generates deterministic stand-in images and score samples at the same
operating point so the full pipeline can be exercised end to end.

## Layout

```
src/aoi/preprocess.py   mask, Lab CLAHE, HSV filter
src/aoi/decision.py     tau threshold policy (reject / review / auto-pass)
src/aoi/metrics.py      confusion, escape & auto-pass rates, AUROC, latency
src/aoi/heatmap.py      patch-feature anomaly heatmap
src/aoi/synthetic.py    synthetic caliper images and score samples
tests/test_aoi.py
main.py                 demo
```

## Offline experiments (V3–V6)

The repository baseline uses **classification**. Use the following commands
from the repository root on private, preprocessed images. Keep partner images,
weights and outputs outside Git. The original demo and tests remain dependency-free.

```bash
# Synthetic smoke test; both anomaly thresholds are examples only.
python experiments/classify.py evaluate experiments/example.csv --views front back --patchcore .5 --efficientad .5
# Optional image and model commands, in a separate virtual environment
python -m pip install pillow ultralytics onnx onnxruntime
python experiments/classify.py infer best.pt sample.png --ng NG --methods 640 1280 tile
python experiments/classify.py fuse diffuse.png left.png right.png new_output
python experiments/classify.py export best.pt
python experiments/classify.py infer best.onnx sample.png --ng NG --methods 640
```

- V3: use the exact NG class name. Tiles overlap by 25% or more. Maximum tile
  probability is exploratory; whole-image classifiers may misclassify crops.
  Check actual classifier center-cropping, especially on portrait images.
- V4: use aligned, same-size exposures from a fixed camera. Inspect review.png
  (white = no usable exposure; diffuse fallback). Compare with originals for
  lost defects. The brightness cutoffs are illustrative, not calibrated.
- V5: copy the example CSV format. One row per part/view, one QC label per
  part. Set usable=1 only after checking image quality. Supply anomaly scores
  from the external models on the same views. Omitted thresholds disable those
  models. Missing views or enabled scores prevent auto-pass. Reconcile against
  the physical inventory: absent parts cannot appear in CSV output.
- V6: export only the classifier. Compare PT and ONNX scores and decisions
  on identical 640 inputs. CPU timings include first-call overhead. No hardware
  speedup or production performance is claimed.

Keep every view of a part in one split. Select thresholds on validation only;
report NG escapes and OK auto-passes with denominators on held-out parts.

[Separate Colab detection experiment](experiments/AOI_V2_V6.ipynb) requires
YOLO bounding boxes and a permitted Drive dataset. It does not consume the
classification checkpoint. Its fusion weights differ from the CLI; keep
these experiments separate. No private production data was used for testing.

### V3 split and operating-point audit

Run locally, with the manifest beside your private images. Include every
physical part (including training parts), one row per required view. For example:

```csv
part_id,split,view,image,qc,usable
T01,train,front,train/T01_front.png,OK,1
V01,val,front,val/V01_front.png,NG,1
S01,test,front,test/S01_front.png,OK,1
```

This is a schema excerpt. Include both QC classes in validation and test.
Mark obscured views with 0. Image paths must match the infer CSV exactly.
Use a fresh output directory. Example from the repository root:

```bash
python experiments/classify.py infer best.pt val/*.png test/*.png --methods 640 1280 tile > predictions.csv
python experiments/audit.py manifest.csv predictions.csv report --views front back
```

- Rejects shared part IDs across splits, duplicate views and byte-identical
  files. Re-encoded copies need manual review. Entirely unlisted parts cannot
  be detected. Missing scores or unusable views prevent automatic release.
- validation_grid.csv sweeps OK confidence from 0.51 to 1.00 at fixed NG
  threshold 0.5. For each method, maximize validation OK releases subject to
  zero observed NG escapes, breaking ties toward stricter confidence. If no
  threshold qualifies, stop. No production threshold is changed.
- summary.csv compares that frozen policy against 0.90 on val and test.
  Binary accuracy uses only complete parts and maximum view score; it is not
  the historical image accuracy. Check complete counts and the OK/NG totals.
  parts.csv lists decisions, peak images, missing views and escape flags.
  Preselect the primary method before inspecting test results. Repeated tuning
  against test requires a new holdout. Zero observed escapes is no guarantee.

### V4 batch lighting pilot

Lock pose, focus, exposure and white balance. For each part and required view,
capture three registered RGB PNGs. Example: photos/A01/front/diffuse.png,
left.png and right.png in the same directory. Repeat for back. Use a white
inspection region on black in optional roi.png (values >127 count); otherwise
counts include background. Use upright, same-size images.

```bash
python -m pip install numpy pillow
python experiments/lighting.py photos report_v4 --views front back
```

Use a new output folder outside photos. Check lighting.csv for each part/view:

- check_input: inspect missing or unreadable inputs, dimensions and ROI.
- check_exposure: inspect white regions in review.png. Retake critical areas
  where texture is obscured. The fused.png fallback there is the diffuse pixel.
- check_alignment: no unresolved exposure flags. Still verify registration,
  focus and known defects by comparing all originals against fused.png.

The CLI flags mean RGB <=8 or any channel >=250. These are starting heuristics,
especially for black coatings. recovered counts pixels flagged under diffuse
light but usable under at least one side light. unresolved counts pixels flagged
in all three. Divide by pixels for ROI fractions. These are exposure proxies,
not defect recall. The ROI limits reporting, not the output image. No alignment
or release decision is automated. Reconcile part folders with the physical list.

### V4.1 frozen Vision Transformer baseline

The demo heatmap.py uses RGB statistics. This separate experiment extracts
actual patch tokens from facebook/dinov2-small, excluding CLS. It does not
fine-tune the encoder, combine models, or change the production release policy.

Use the V3 manifest format above and consistent, unmarked crops. Keep every
view of a physical part in the same split. Only usable train/OK images enter
the reference bank for that view. Keep backgrounds and pose consistent.
For a fresh Python 3.12 environment:

```bash
python -m pip install torch==2.7.1 transformers==4.52.4 numpy pillow safetensors
python experiments/dino.py manifest.csv dino_report
# Local folder containing config.json and model.safetensors
python experiments/dino.py manifest.csv offline_report --model /path/to/dinov2-small --offline
DINO_LOCAL=/path/to/dinov2-small python -m unittest discover -s tests -v
```

The default first run downloads weights. Images stay local. Use a new output
directory. At 518 pixels the grid is 37 by 37. Letterboxing preserves aspect
ratio and patch centers in padding are excluded. Each patch uses minimum
cosine distance to same-view reference patches. scores.csv contains the mean
of the highest 1% of distances per image (0–2, higher is more anomalous).
Missing references and unusable rows have blank scores and require review.
Check missing views against inventory separately. Numbered PNG overlays
saturate red at distance 0.5 for visualization only. Matching NPY grids retain
raw distances with NaN for padding. Use validation parts to calibrate a separate
threshold; never interpret distances as YOLO probabilities. Compare on the
same held-out parts. Runtime and memory grow with the reference bank.

### V4.2 paired few-shot validation

Use the V4.1 dependencies and V3 manifest. Inspired by AnomalyDINO, this is
a caliper-specific sensitivity study, not a reproduction of the full paper.

```bash
python experiments/fewshot.py manifest.csv study_v42 --views front back --shots 1 2 4 8 --repeats 5
```

For offline use add the same --model and --offline flags as V4.1. Each seed
shuffles complete train OK part IDs once. Smaller banks are prefixes of larger
ones, using the same IDs across views. Reduce the largest shot count if needed.
Validation score = maximum V4.1 score across required views. No test images
are loaded. Incomplete parts appear in excluded.csv when present; they require
review and are not counted as passes. Check physical inventory independently.

summary.csv reports validation AUROC mean, population SD, range and distinct
bank counts. runs.csv has class counts, scores.csv has part scores, and
references.csv records bank membership. Repeated banks are not independent.
This measures ranking, not release rates. Freeze the design before testing.

### V4.3 validation-only domain adaptation baseline

Use V4.1 dependencies. Add domain (lab or factory) to the V3 manifest.
Assign each part to exactly one domain and split. For each view, supply
usable QC-confirmed train OK images in both domains. The lab bank stays
fixed. Shift each factory query token by the difference between lab and
factory training centroids (equal weight per image), then L2-normalize.
This is feature mean alignment with a frozen encoder. No test images are read.

```bash
python experiments/domain_demo.py synthetic43
python experiments/domain.py synthetic43/manifest.csv report43 --views front --threshold 0.2
```

The demo uses four lab references, four factory calibration images and eight
factory validation images. Factory RGB gains are 1.25/1.05/0.8 with offset 12.
The example cutoff is illustrative. Prespecify a cutoff for paired runs.
Add --model /path/to/dinov2-small --offline to use local weights.
Use fresh directories. Inspect alignment.csv counts, parts.csv paired scores
(max over views) and summary.csv. Missing views force review and are excluded
from AUROC. Check the physical inventory for completely absent parts.
On the synthetic pilot both conditions had 0/4 missed NG, 0/4 OK reviews
and AUROC 1.0. No decision improvement was demonstrated. This experiment
does not change the production policy or establish real-world performance.

### V4.4 registered cross-light experiment

Use V4.1 dependencies. Run one fixed view per experiment. Create lights.csv
inside the input root with part_id,folder,split,qc columns. One unique part
per row. Each folder relative to root contains registered diffuse.png, left.png,
right.png. Check alignment manually first. Only train OK and validation OK/NG
are accepted. Use fresh output directories.

```bash
python experiments/crosslight.py demo44 report44 --demo --size 224 --cutoff 0.2
python experiments/crosslight.py private_photos private_report --size 518 --cutoff 0.2
```

Add --offline --model /path/to/dinov2-small for local weights. Each method uses
its own same-condition OK bank. Frozen DINO patch queries attend to the other
lights at the same position with cosine softmax (temperature 0.1), exposure
coverage priors and residuals. No learned projection or fine-tuning. The V4
brightness comparator fuses pixels before encoding. ROI masks scope exposure
counts only. Inspect unresolved pixels in numbered review.png masks. A patch
without any usable light stops the run. Scores never authorize release.

[Demo results](experiments/synthetic_v44/summary.csv) use 2 reference parts,
4 OK and 4 NG validation parts. Synthetic glare is centered over the defect
in the diffuse channel by design. At 0.2 diffuse missed all four, all other
methods missed none. All ranked perfectly, so this demonstrates cutoff sensitivity,
not superiority. In parts.csv lost_vs_any_light flags NG detected under at
least one light but missed by attention. Calibrate each method separately on
real validation parts before a held-out comparison at matched review burden.

### V4.5 learned cross-light attention

Use V4.4 inputs and V4.1 dependencies. Omit --demo for real registered triplets.

```bash
python experiments/crosslight.py demo45 report45 --demo --size 224 --cutoff 0.2 --learn
```

DINOv2 stays frozen. Two shared 16-dimensional query/key projections train
on train OK patches only (seed 42, 80 AdamW steps). A randomly selected light
at each sampled location is replaced by a random diffuse patch. The head
learns to predict the original coverage-weighted mean direction via cosine
loss. This proxy corruption is not a physical reflection model. Training
runs once before validation scoring. Keep head.pt with the corresponding
encoder and image size. The CLI retrains on each run. No production policy
changes. Without --learn the original fixed baseline remains the default.

[Paired demo](experiments/synthetic_v45/summary.csv) and
[part scores](experiments/synthetic_v45/parts.csv): two synthetic reference
parts and eight validation parts. No observed gain over fixed attention.
Inspect lost_vs_fixed and lost_learned_vs_any_light for missed NG cases.
The common cutoff is illustrative. Compare realistic glare and subtle defects
at matched OK review rates before choosing a fusion strategy.

### V4.6 paired lighting stress test

Use V4.1 dependencies and a new output folder:

```bash
python experiments/stress.py stress46 --pairs 4 --cutoff 0.2
```

Offline: append --offline --model /path/to/dinov2-small. One V4.5 head and
six method-specific reference banks are fitted once on two synthetic OK parts.
Four held-out texture seeds each supply a matched OK/NG pair per condition
(104 triplets, not 104 independent parts). Images are 64 square upscaled to
224. The base diffuse hotspot overlaps the defect. Sweeps vary one factor:
added common glare peak in intensity units, fractional local darkening before
glare, 11-pixel-long bright scratch width replacing the blob, or horizontal
hotspot shift in source pixels. No physical sizes are inferred.

[Summary](experiments/synthetic_v46/summary.csv) and [paired cases](experiments/synthetic_v46/cases.csv).
The shared triplet gate excludes full patches without usable exposure for
all methods. Retakes are separate from scored denominators. Inspect remaining
unresolved pixels in review.png. At shadow 0.35 both attention variants
already flagged all four OK cases. At shift 10 brightness fusion flagged
4/4 OK versus 0/4 for both attention variants. At glare 180 and 300 all
cases required retakes. These are fixture-specific results at a common
uncalibrated threshold, not production operating limits.

### V4.7 shadow reference augmentation

Use the V4.6 environment and a new output folder.

```bash
python experiments/stress.py stress47 --augment --pairs 4 --cutoff 0.2
python experiments/shadow_audit.py stress47
```

Optional offline flags for the first command: --model /path/to/dinov2-small --offline.
The same frozen learned head scores both banks. Add four localized shadow
strengths (25%, 50%, 78%, 95%) to each of two OK training images. This
expands the bank from two to ten entries, not ten independent parts.
Distances can only decrease, so check new misses before accepting fewer flags.
Extra sweeps move the shadow center from (50,32) to (45,36) or replace the
blob with a one-pixel scratch under the original shadow.

[Paired decisions](experiments/synthetic_v47/paired.csv) compare learned vs
shadow_bank on the same exposures. Across nine shadow conditions, OK flags
fell from 32/36 to 0/36 and NG misses stayed 0/36. The same four paired seeds
are reused across levels. Of 152 total triplets, 20 glare retakes had no
decision. See [scores](experiments/synthetic_v47/cases.csv) and
[all methods](experiments/synthetic_v47/summary.csv). Synthetic validation
only: the same shadow generator is used for augmentation and evaluation.
No production threshold or default bank was changed.

### V4.8–4.10 foreground, registration and local comparison

Optional separate Python 3.12 environment. Keep private images and reports
outside the repository. Supply upright, tightly cropped RGB PNGs with unique
names. Include reference files in the same folder. pairs.csv has two columns
image,reference with one filename pair per row, matched by physical view.
Use fresh folders (segmentation skips existing masks for resuming).

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 transformers==4.57.6 pillow numpy safetensors opencv-python-headless
python experiments/segment_parts.py crops masks
python experiments/spatial.py crops masks pairs.csv report
```

SAM2.1 Tiny uses a fixed box inset 5% horizontally and 7% vertically.
Inspect masks before scoring, especially holes and fixtures. Pass local model
folders with --model to each command for offline use. The DINO command also
accepts --offline. No fine-tuning is performed.

Registration estimates centroid translation, area-based scale and rotation
within 24 degrees on each side. Only patch coordinates are transformed.
DINOv2 Small at 518 uses patches with at least 60% mask coverage and limits
reference matches to a 56-pixel radius. The top 1% mean distance is a review
signal, not a calibrated probability. X/Y in spatial.csv use the padded
518 canvas. Red overlays visualize differences and yellow circles mark peaks.
No nearby match means no score for that patch. Check review_alignment rows
(IoU below .75 or coverage below .90) manually. Both gates are exploratory.
Improved silhouette overlap does not establish detection accuracy.

### V4.11 paired multiscale stability audit

Use the V4.10 dependencies, masks and pair manifest. Compare the same crops,
masks and same-view reference at both resolutions. Run in a new output folder.

```bash
python experiments/multiscale.py crops masks pairs.csv report411
```

Use --model /path/to/dinov2-small --offline for local weights. Each panel shows
masked input, 518 heatmap, then 770 heatmap. Registration is estimated once
at 518 and reused with the same normalized search radius. scores.csv lists
top 1% mean distances, normalized peak coordinates on padded square canvases,
peak separation as a fraction of canvas width and Dice overlap of the top
5% patch regions (including ties) rasterized to 518. The near flag means
peak distance at most 0.10. Review pairs below 0.75 silhouette IoU or 90%
match coverage on either grid first. These exploratory thresholds describe
repeatability, not defect accuracy. A larger input cannot restore lost detail.
