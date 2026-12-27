import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from aoi.decision import Decision, decide, sweep_tau
from aoi.heatmap import anomaly_heatmap, hotspots, patch_features
from aoi.metrics import (accuracy, auroc, auto_pass_rate, confusion,
                         escape_rate, latency_stats, review_rate)
from aoi.preprocess import (apply_mask, clahe_l_channel, foreground_mask,
                            foreground_ratio, hsv_filter, preprocess)
from aoi.synthetic import synthetic_caliper, synthetic_scores


class TestPreprocess(unittest.TestCase):
    def test_mask_finds_ring(self):
        img = synthetic_caliper()
        mask = foreground_mask(img)
        ratio = foreground_ratio(mask)
        self.assertGreater(ratio, 0.2)
        self.assertLess(ratio, 0.8)
        self.assertFalse(mask[0][0])          # corner is background
        self.assertTrue(mask[32][32 + 19])    # on the ring

    def test_apply_mask_zeroes_background(self):
        img = synthetic_caliper()
        out = apply_mask(img, foreground_mask(img))
        self.assertEqual(out[0][0], (0, 0, 0))

    def test_clahe_keeps_shape_and_range(self):
        img = synthetic_caliper()
        out = clahe_l_channel(img)
        self.assertEqual(len(out), len(img))
        self.assertEqual(len(out[0]), len(img[0]))
        for row in out:
            for px in row:
                self.assertTrue(all(0 <= c <= 255 for c in px))

    def test_hsv_filter_cuts_dark_background(self):
        out = hsv_filter(synthetic_caliper())
        self.assertEqual(out[0][0], (0, 0, 0))

    def test_full_pipeline(self):
        img, mask = preprocess(synthetic_caliper(defect=True))
        self.assertEqual(len(img), 64)
        self.assertGreater(foreground_ratio(mask), 0.2)


class TestDecisionMetrics(unittest.TestCase):
    def test_decide_zones(self):
        self.assertIs(decide(0.9), Decision.REJECT)
        self.assertIs(decide(0.5), Decision.REJECT)
        self.assertIs(decide(0.05), Decision.AUTO_PASS)
        self.assertIs(decide(0.3), Decision.REVIEW)
        with self.assertRaises(ValueError):
            decide(1.5)

    def test_v2_operating_point(self):
        samples = synthetic_scores()
        self.assertEqual(escape_rate(samples, tau=0.5), 0.0)
        self.assertAlmostEqual(auto_pass_rate(samples, tau=0.5), 0.20, places=6)
        self.assertGreater(review_rate(samples), 0.5)

    def test_confusion_accuracy_auroc(self):
        samples = [(0.9, True), (0.8, True), (0.1, False), (0.6, False)]
        c = confusion(samples)
        self.assertEqual((c["tp"], c["fp"], c["tn"], c["fn"]), (2, 1, 1, 0))
        self.assertAlmostEqual(accuracy(samples), 0.75)
        self.assertAlmostEqual(auroc([(0.9, True), (0.1, False)]), 1.0)
        self.assertAlmostEqual(auroc([(0.1, True), (0.9, False)]), 0.0)

    def test_sweep_and_latency(self):
        sweep = sweep_tau(synthetic_scores())
        self.assertEqual(set(sweep), {0.3, 0.4, 0.5, 0.6, 0.7})
        stats = latency_stats([5.77, 5.0, 6.5, 5.77])
        self.assertAlmostEqual(stats["max"], 6.5)
        self.assertGreater(stats["mean"], 5.0)


class TestHeatmap(unittest.TestCase):
    def test_defect_lights_up(self):
        ok_pre, ok_mask = preprocess(synthetic_caliper(defect=False))
        ng_pre, ng_mask = preprocess(synthetic_caliper(defect=True))
        ref = [f for _, _, f in patch_features(ok_pre, ok_mask)]
        heat = anomaly_heatmap(ng_pre, ref, ng_mask)
        self.assertTrue(heat)
        self.assertTrue(all(0.0 <= s <= 1.0 for _, _, s in heat))
        self.assertTrue(hotspots(heat, threshold=0.9))


if __name__ == "__main__":
    unittest.main()
