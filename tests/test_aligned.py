"""位置をそろえた製品向けの検知器のテスト（重みは乱数、ダウンロード不要）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.test_pyramid_vit import _has, _tiny_vit


@unittest.skipUnless(_has("numpy"), "numpy が必要です")
class BlockTest(unittest.TestCase):
    def test_blocks_round_trip(self) -> None:
        import numpy as np

        from adbench.aligned_openvino import from_blocks, to_blocks

        grid = np.arange(8 * 12).reshape(8, 12, 1)
        np.testing.assert_array_equal(from_blocks(to_blocks(grid)[..., 0], 8, 12), grid[..., 0])

    def test_each_patch_sees_only_its_neighbours(self) -> None:
        import numpy as np

        from adbench.aligned_openvino import allowed_pairs, surroundings, to_blocks

        rows, cols = np.mgrid[1:9, 1:13]  # 0 は画像の外側
        grid = np.stack([rows, cols], -1)
        for reach in (0, 1, 2):
            allowed = allowed_pairs(reach)
            for own, near in zip(to_blocks(grid), surroundings(grid, reach), strict=True):
                for patch, mask in zip(own, allowed, strict=True):
                    seen = {tuple(p) for p in near[mask] if p.all()}
                    expected = {
                        (r, c)
                        for r in range(patch[0] - reach, patch[0] + reach + 1)
                        for c in range(patch[1] - reach, patch[1] + reach + 1)
                        if 1 <= r <= 8 and 1 <= c <= 12
                    }
                    self.assertEqual(seen, expected)


@unittest.skipUnless(
    _has("torch", "timm", "openvino", "nncf", "cv2"), "torch / timm / openvino / nncf が必要です"
)
class AlignedDetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import cv2
        import numpy as np

        from adbench.aligned_openvino import AlignedDetector, export_tile_model

        cls.folder = tempfile.TemporaryDirectory()
        # 左右で模様が違う製品。同じ模様が反対側にあっても、場所が違えば異常になる。
        base = np.full((448, 896, 3), 90, np.uint8)
        noise = np.random.default_rng(1).integers(0, 200, (448, 448, 3), dtype=np.uint8)
        base[:, :448] = cv2.GaussianBlur(noise, (0, 0), 3)
        cls.base = base

        def good(seed: int):
            shake = np.random.default_rng(seed).integers(-4, 5, base.shape)
            return np.clip(base + shake, 0, 255).astype(np.uint8)

        cls.good = staticmethod(good)
        export_tile_model(Path(cls.folder.name), [good(i) for i in range(3)], block=1, vit=_tiny_vit())
        cls.detector = AlignedDetector(Path(cls.folder.name), zoom=1.0, score_pixels=(400, 1600))
        cls.detector.fit([lambda i=i: good(i) for i in range(6)])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def test_plain_patch_in_patterned_area_is_found(self) -> None:
        import numpy as np

        image = self.good(50)
        image[196:252, 196:252] = 90  # 右半分の無地と同じ色
        score, heatmap = self.detector.predict(image)
        self.assertEqual(heatmap.shape, (32, 64))
        self.assertGreater(score, self.detector.predict(self.good(51))[0])
        row, col = np.unravel_index(heatmap.argmax(), heatmap.shape)
        self.assertTrue(12 <= row <= 19 and 12 <= col <= 19)

    def test_mask_hides_the_defect(self) -> None:
        import numpy as np

        image = self.good(50)
        image[196:252, 196:252] = 90
        mask = np.full(image.shape[:2], 255, np.uint8)
        mask[150:300, 150:300] = 0
        score, _ = self.detector.predict(image)
        self.detector.mask = mask
        try:
            masked, _ = self.detector.predict(image)
        finally:
            self.detector.mask = None
        self.assertLess(masked, score)

    def test_goods_stay_within_the_limit(self) -> None:
        # 登録した良品は、自分自身と比べるので必ず上限を下回る。
        self.assertLess(self.detector.predict(self.good(0))[1].max(), 0)

    def test_one_option_switches_the_method(self) -> None:
        from adbench.aligned_openvino import AlignedDetector
        from adbench.pyramid_openvino import load_detector

        detector = load_detector(Path(self.folder.name), for_aligned=True, zoom=1.0)
        self.assertIsInstance(detector, AlignedDetector)
        detector.fit([lambda i=i: self.good(i) for i in range(3)])
        self.assertEqual(detector.predict(self.good(9))[1].shape, (32, 64))

    def test_other_size_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.detector.predict(self.base[:, :800])


if __name__ == "__main__":
    unittest.main()
