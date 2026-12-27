"""Demo: preprocessing pipeline + threshold policy on synthetic data."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from aoi.decision import sweep_tau
from aoi.heatmap import anomaly_heatmap, hotspots, patch_features
from aoi.metrics import accuracy, auroc, review_rate
from aoi.preprocess import foreground_ratio, preprocess
from aoi.synthetic import synthetic_caliper, synthetic_scores


def main():
    ok_img = synthetic_caliper(defect=False)
    ng_img = synthetic_caliper(defect=True)

    t0 = time.perf_counter()
    ok_pre, ok_mask = preprocess(ok_img)
    ng_pre, ng_mask = preprocess(ng_img)
    dt = (time.perf_counter() - t0) / 2 * 1000
    print(f"preprocess: foreground ratio OK={foreground_ratio(ok_mask):.2f} "
          f"NG={foreground_ratio(ng_mask):.2f}, {dt:.2f} ms/image")

    ref = [f for _, _, f in patch_features(ok_pre, ok_mask)]
    heat = anomaly_heatmap(ng_pre, ref, ng_mask)
    print(f"heatmap: {len(heat)} patches, hotspots={len(hotspots(heat))} "
          f"(defect region should light up)")

    samples = synthetic_scores()
    print(f"classifier samples: n={len(samples)} "
          f"accuracy@tau0.5={accuracy(samples):.3f} AUROC={auroc(samples):.3f} "
          f"review_rate={review_rate(samples):.2f}")
    for tau, m in sweep_tau(samples).items():
        print(f"  tau={tau:.1f}  NG escape={m['escape']:.3f}  "
              f"OK auto-pass={m['auto_pass']:.3f}")
    print("V2 reference: val 100% / test 75% / 5.77 ms, "
          "tau=0.5 escape 0, auto-pass 20%")


if __name__ == "__main__":
    main()
