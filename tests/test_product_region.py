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


def _features(product, seed: int):
    """製品のパッチだけ、特徴の 1 つ目が大きい、小さな合成の特徴。"""
    import numpy as np

    features = np.random.default_rng(seed).normal(0, 0.3, (2, 256, 6)).astype(np.float32)
    features[:, :, 0] += product.reshape(-1) * 3
    return features


@unittest.skipUnless(_has("numpy", "cv2"), "numpy / opencv が必要です")
class MarkedRegionTest(unittest.TestCase):
    def setUp(self) -> None:
        import cv2
        import numpy as np

        from adbench.product_region import MarkedRegion

        self.product = np.zeros((16, 16), np.float32)
        self.product[4:10, 6:12] = 1
        mask = cv2.resize(self.product, (800, 600), interpolation=cv2.INTER_NEAREST) * 255
        self.masks = [mask.astype(np.uint8)] * 3
        self.region = MarkedRegion.fit([_features(self.product, s) for s in range(3)], self.masks)

    def test_finds_the_product_where_it_moved(self) -> None:
        import numpy as np

        mask = self.region.mask(_features(np.roll(self.product, 3, axis=1), 9), 800 / 600)
        self.assertEqual(mask.shape, (480, 640))
        self.assertTrue(mask[120:300, 360:600].all())
        self.assertFalse(mask[:, :300].any())
        self.assertFalse(mask[350:].any())

    def test_inspects_everything_when_the_product_is_missing(self) -> None:
        import numpy as np

        self.assertTrue(self.region.mask(_features(np.zeros((16, 16)), 9), 1.0).all())

    def test_needs_both_product_and_background(self) -> None:
        import numpy as np

        from adbench.product_region import MarkedRegion

        with self.assertRaises(ValueError):
            MarkedRegion.fit([_features(self.product, 0)], [np.zeros((600, 800), np.uint8)])


if __name__ == "__main__":
    unittest.main()
