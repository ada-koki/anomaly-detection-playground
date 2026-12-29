"""位置と向きをそろえる前処理のテスト。"""

from __future__ import annotations

import importlib.util
import unittest

_READY = all(importlib.util.find_spec(name) is not None for name in ("cv2", "numpy"))


def _part(angle: float, shift: tuple[int, int], dark: bool = True):
    """左端が太い、ねじに似た図形を描く。"""
    import cv2
    import numpy as np

    image = np.zeros((600, 600, 3), dtype=np.uint8)
    cv2.rectangle(image, (150, 285), (450, 315), (200, 200, 200), -1)
    cv2.rectangle(image, (150, 240), (180, 360), (200, 200, 200), -1)
    matrix = cv2.getRotationMatrix2D((300, 300), angle, 1.0)
    matrix[:, 2] += shift
    image = cv2.warpAffine(image, matrix, (600, 600))
    return 255 - image if dark else image


@unittest.skipUnless(_READY, "numpy / opencv が必要です")
class AlignmentTest(unittest.TestCase):
    def test_any_pose_maps_to_the_same_picture(self) -> None:
        import numpy as np

        from adbench.alignment import align

        for dark in (True, False):
            reference, _ = align(_part(0, (0, 0), dark))
            for angle, shift in ((30, (20, -10)), (95, (0, 30)), (180, (-15, 0)), (290, (10, 10))):
                moved, _ = align(_part(angle, shift, dark))
                difference = np.abs(moved.astype(int) - reference).mean()
                self.assertLess(difference, 3, (dark, angle))

    def test_map_returns_to_the_original_position(self) -> None:
        import numpy as np

        from adbench.alignment import align, restore_map

        image = _part(40, (12, -20))
        image[180:200, 200:220] = (0, 0, 255)
        band, matrix = align(image, 0.6)
        self.assertEqual(band.shape, (360, 600, 3))
        red = (band[..., 2].astype(np.float32) - band[..., 1]).clip(0)
        restored = restore_map(red, matrix, band.shape[:2], image.shape[:2])
        rows, cols = np.nonzero(restored > restored.max() / 2)
        self.assertAlmostEqual(rows.mean(), 189.5, delta=2)
        self.assertAlmostEqual(cols.mean(), 209.5, delta=2)

    def test_blank_image_is_rejected(self) -> None:
        import numpy as np

        from adbench.alignment import align

        with self.assertRaises(ValueError):
            align(np.full((100, 100, 3), 127, dtype=np.uint8))
        with self.assertRaises(ValueError):
            align(_part(0, (0, 0)), 0)


if __name__ == "__main__":
    unittest.main()
