#!/usr/bin/env python3
"""Unit tests for PlacementPolicy switch-back, burst guard, and sweep helpers."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "shared"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from placement_policy import PlacementPolicy
from phase_b_sweep import estimate_empirical_crossover, quantile


class TestPlacementPolicyPhaseB(unittest.TestCase):
    def test_burst_contaminated_small_payload_does_not_inflate_bw(self):
        p = PlacementPolicy(pipeline="phase_b", probe_interval=5)
        # Seed baseline at ~3.2 Mbps (400_000 B/s)
        p.update_bandwidth(1_409_801, 3.52)
        baseline = p._bandwidth_ema
        self.assertAlmostEqual(baseline / 125.0, 3204.1, delta=5.0)

        # Tiny thumbnail drains in 3.5 ms inside TBF burst -> ~46.8 Mbps fake spike
        p.update_bandwidth(20_484, 0.0035, is_probe=False)
        self.assertEqual(p._bandwidth_ema, baseline)

    def test_fast_switch_back_on_abrupt_drop(self):
        p = PlacementPolicy(pipeline="phase_b", probe_interval=5)
        p.update_src_preprocess_time(0.794)
        p.update_dst_full_time(0.067)
        p.update_dst_remain_time(0.0008)
        p.update_thumb_bytes(20_484)

        # High BW (25.6 Mbps) -> picks destination
        p.update_bandwidth(1_409_801, 0.44)
        d1 = p.decide(1_409_801)
        self.assertEqual(d1.decision, "destination")

        # Sudden drop to 3.2 Mbps (1.41 MB takes 3.52 s) -> switches back within 1 update!
        p.update_bandwidth(1_409_801, 3.52)
        d2 = p.decide(1_409_801)
        self.assertEqual(d2.decision, "source_thumbnail")

    def test_probe_triggers_after_interval_and_enables_upward_switch(self):
        p = PlacementPolicy(pipeline="phase_b", probe_interval=4)
        p.update_src_preprocess_time(0.794)
        p.update_dst_full_time(0.067)
        p.update_dst_remain_time(0.0008)
        p.update_thumb_bytes(20_484)
        p.update_bandwidth(1_409_801, 3.52)  # ~3.2 Mbps

        for i in range(4):
            self.assertFalse(p.should_probe(), f"Unexpected probe at iter {i}")
            est = p.decide(1_409_801)
            self.assertEqual(est.decision, "source_thumbnail")

        # After 4 consecutive source_thumbnail decisions, probe should trigger
        self.assertTrue(p.should_probe())
        p.mark_probed()
        self.assertFalse(p.should_probe())

        # Probe observes 25.6 Mbps (128 KB in 40 ms) -> switches upward!
        p.update_bandwidth(131_072, 0.041, is_probe=True)
        est_up = p.decide(1_409_801)
        self.assertEqual(est_up.decision, "destination")

    def test_phase_a_compatibility(self):
        p = PlacementPolicy(pipeline="phase_a")
        p.update_bandwidth(157_000, 0.25)
        est = p.decide(157_000, 603_292)
        self.assertEqual(est.decision, "destination")


class TestSweepHelpers(unittest.TestCase):
    def test_quantile_and_crossover_fit(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(quantile(vals, 0.25), 2.0)
        self.assertAlmostEqual(quantile(vals, 0.75), 4.0)

        # Synthetic data with true crossover at 16,000 Kbps:
        # margin(BW) = 11_200_000 / BW - 700
        bws = [8000, 12000, 16000, 20000, 25000]
        summary = {}
        for bw in bws:
            summary[(bw, "source_thumbnail")] = [1.0] * 5
            summary[(bw, "destination")] = [1.0 + (11_200.0 / bw - 0.7)] * 5
        bw_cross = estimate_empirical_crossover(bws, summary)
        self.assertIsNotNone(bw_cross)
        self.assertAlmostEqual(bw_cross, 16000.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

