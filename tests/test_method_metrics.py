import unittest

from kl8Forecasting import method_metrics


class TestMethodMetrics(unittest.TestCase):
    def test_build_we_baseline_pool_prefers_intersection_then_q02_then_q08(self):
        q02 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        q08 = [5, 6, 7, 20, 21, 22, 23, 24, 25, 26, 27, 28]
        result = method_metrics.build_we_baseline_pool(q02, q08, size=10)
        self.assertEqual(result, [5, 6, 7, 1, 2, 3, 4, 8, 9, 10])

    def test_build_we_baseline_pool_uses_q08_when_q02_insufficient(self):
        q02 = [1, 2, 3]
        q08 = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        result = method_metrics.build_we_baseline_pool(q02, q08, size=10)
        self.assertEqual(result, [3, 1, 2, 4, 5, 6, 7, 8, 9, 10])

    def test_full_hit_flag_subset(self):
        actual = set(range(1, 21))
        predicted = set(range(1, 11))
        self.assertTrue(method_metrics.full_hit_flag(predicted, actual, expected_size=10, require_equal=False))

        predicted_bad = set([1, 2, 3, 4, 5, 6, 7, 8, 9, 21])
        self.assertFalse(method_metrics.full_hit_flag(predicted_bad, actual, expected_size=10, require_equal=False))

    def test_full_hit_flag_exact(self):
        actual = set(range(1, 21))
        predicted = set(range(1, 21))
        self.assertTrue(method_metrics.full_hit_flag(predicted, actual, expected_size=20, require_equal=True))

        predicted_bad = set(range(2, 22))
        self.assertFalse(method_metrics.full_hit_flag(predicted_bad, actual, expected_size=20, require_equal=True))


if __name__ == '__main__':
    unittest.main()
