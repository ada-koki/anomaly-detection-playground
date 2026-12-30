"""製品の領域を求める処理のテスト（合成画像だけを使う）。"""

from __future__ import annotations

import importlib.util
import unittest


def _has(*names: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in names)


def _scene(seed: int, dust: bool = False):
    """緑の台に、穴のある黄色い製品を置いた画像。"""
    import numpy as np

    noise = np.random.default_rng(seed).integers(-6, 7, (600, 800, 3))
    image = np.full((600, 800, 3), (60, 110, 20)) + noise
    image[200:400, 300:500] = (70, 200, 220)
    image[280:320, 380:420] = (60, 110, 20)
    if dust:
        image[60:75, 60:75] = (250, 250, 250)
    return image.clip(0, 255).astype(np.uint8)


@unittest.skipUnless(_has("numpy", "cv2"), "numpy / opencv が必要です")
class ProductRegionTest(unittest.TestCase):
    def _region(self):
        from adbench.product_region import ProductRegion

        return ProductRegion.fit([_scene(seed) for seed in range(4)])

    def test_keeps_the_product_and_drops_dust(self) -> None:
        mask = self._region().mask(_scene(9, dust=True))
        self.assertEqual(mask.shape, (480, 640))
        self.assertTrue(mask[160:320, 240:400].all(), "製品と、その内側の穴は検査する")
        self.assertFalse(mask[40:70, 40:70].any(), "背景のごみは検査しない")
        self.assertLess(mask.mean(), 0.15)

    def test_inspects_everything_when_the_product_is_missing(self) -> None:
        import numpy as np

        empty = np.full((600, 800, 3), (60, 110, 20), np.uint8)
        self.assertTrue(self._region().mask(empty).all())

    def test_is_disabled_when_the_product_reaches_the_border(self) -> None:
        import numpy as np

        from adbench.product_region import ProductRegion

        textures = np.random.default_rng(0).integers(0, 256, (3, 600, 800, 3), np.uint8)
        textures[:, :, :400] //= 8
        self.assertIsNone(ProductRegion.fit(list(textures)))


if __name__ == "__main__":
    unittest.main()
