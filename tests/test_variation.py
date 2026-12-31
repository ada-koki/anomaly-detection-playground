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

    def test_none_turns_every_change_off(self) -> None:
        import numpy as np

        from adbench.variation import Variation, vary

        image = np.random.default_rng(0).integers(0, 256, (60, 80, 3), np.uint8)
        off = Variation(brightness=None, color=None, slope=None, shift=None, rotation=None,
                        shadow=None, blur=None, noise=None)
        self.assertTrue(np.array_equal(vary(image, np.random.default_rng(1), off), image))

    def test_shift_is_in_pixels(self) -> None:
        import numpy as np

        from adbench.variation import Variation, vary

        image = np.random.default_rng(0).integers(0, 256, (60, 80, 3), np.uint8)
        only = Variation(brightness=None, color=None, slope=None, shift=(5, 5), rotation=None,
                         shadow=None, blur=None, noise=None)
        moved = vary(image, np.random.default_rng(1), only)
        self.assertTrue(np.array_equal(moved[5:, 5:], image[:-5, :-5]))


class VariationSettingsTest(unittest.TestCase):
    def test_share_chooses_groups_of_five(self) -> None:
        from adbench.variation import Variation

        for share, count in ((0, 0), (0.2, 20), (0.5, 50), (1, 100)):
            chosen = [Variation(share=share).applies_to(number) for number in range(100)]
            self.assertEqual(sum(chosen), count)
            self.assertEqual(sum(chosen[1::5]), count // 5)

    def test_wrong_values_are_refused(self) -> None:
        from adbench.variation import Variation

        for wrong in ({"share": 1.5}, {"blur": (-1, 2)}, {"noise": (8, 1)}):
            with self.assertRaises(ValueError):
                Variation(**wrong)


if __name__ == "__main__":
    unittest.main()
