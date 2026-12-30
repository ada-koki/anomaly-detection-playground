"""良品に変化を加える処理のテスト（合成画像だけを使う）。"""

from __future__ import annotations

import importlib.util
import unittest


def _has(*names: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in names)


@unittest.skipUnless(_has("numpy", "cv2"), "numpy / opencv が必要です")
class VariationTest(unittest.TestCase):
    def test_changes_are_mild_and_repeatable(self) -> None:
        import numpy as np

        from adbench.variation import vary

        image = np.full((120, 160, 3), 100, np.uint8)
        results = [vary(image, np.random.default_rng(seed)) for seed in range(20)]
        for result in results:
            self.assertEqual((result.shape, result.dtype), (image.shape, image.dtype))
            self.assertTrue(40 < result.mean() < 160)
        self.assertGreater(np.std([result.mean() for result in results]), 5)
        again = vary(image, np.random.default_rng(3))
        self.assertTrue(np.array_equal(again, results[3]))


if __name__ == "__main__":
    unittest.main()
