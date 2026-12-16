import unittest

from ebm_eval.hardware import evaluate_hardware_alignment, highest_feasible_tier


class TestHardwareAlignment(unittest.TestCase):
    def test_mobile_6gb_int8_barely_fits_and_int4_has_headroom(self) -> None:
        alignment = evaluate_hardware_alignment(profile_keys=["mobile_6gb"])["mobile_6gb"]
        by_tier = {entry.tier: entry for entry in alignment}

        # FP16 weights are far over the 3.5 GB app budget.
        self.assertFalse(by_tier["FP16"].fits_device)

        # INT8 weights fit by file size alone but leave almost no room for the
        # KV cache and runtime buffers (the report treats this as "barely").
        self.assertTrue(by_tier["INT8"].fits_device)
        self.assertLessEqual(by_tier["INT8"].headroom_gb, 0.2)

        # INT4 and below leave real headroom, so INT4 is the practical choice.
        for tier in ("INT4", "INT3", "INT2"):
            self.assertTrue(by_tier[tier].fits_device)
            self.assertGreaterEqual(by_tier[tier].headroom_gb, 1.0)

        # Highest tier that fits by weight size alone is INT8 (3.4 GB).
        best = highest_feasible_tier("mobile_6gb")
        self.assertIsNotNone(best)
        self.assertEqual(best.tier, "INT8")
        self.assertAlmostEqual(best.memory_gb, 3.4, places=2)


if __name__ == "__main__":
    unittest.main()
