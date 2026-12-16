import unittest

from ebm_eval.hardware import evaluate_hardware_alignment, highest_feasible_tier


class TestHardwareAlignment(unittest.TestCase):
    def test_mobile_6gb_ceiling_mandates_int4(self) -> None:
        alignment = evaluate_hardware_alignment(profile_keys=["mobile_6gb"])["mobile_6gb"]
        by_tier = {entry.tier: entry for entry in alignment}

        self.assertFalse(by_tier["FP16"].fits_device)
        self.assertFalse(by_tier["INT8"].fits_device)
        self.assertTrue(by_tier["INT4"].fits_device)
        self.assertTrue(by_tier["INT3"].fits_device)
        self.assertTrue(by_tier["INT2"].fits_device)

        best = highest_feasible_tier("mobile_6gb")
        self.assertIsNotNone(best)
        self.assertEqual(best.tier, "INT4")
        self.assertAlmostEqual(best.memory_gb, 2.2, places=2)


if __name__ == "__main__":
    unittest.main()
