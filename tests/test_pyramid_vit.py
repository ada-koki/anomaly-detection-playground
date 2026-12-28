"""3 段階 Attention ViT と OpenVINO 検知器のテスト（重みは乱数、ダウンロード不要）。"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


def _has(*names: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in names)


def _tiny_vit(depth: int = 2, img_size: int = 448):
    import torch
    from timm.models.vision_transformer import VisionTransformer

    torch.manual_seed(0)
    return VisionTransformer(
        img_size=img_size,
        patch_size=14,
        embed_dim=24,
        depth=depth,
        num_heads=2,
        num_classes=0,
        init_values=1.0,
        dynamic_img_size=True,
    ).eval()


@unittest.skipUnless(_has("torch", "timm"), "torch / timm が必要です")
class PyramidVitTest(unittest.TestCase):
    def test_every_patch_is_counted_exactly_once(self) -> None:
        from adbench.pyramid_vit import MASKED, neighbour_tables

        for cell in (4, 8):
            _, bias = neighbour_tables(3, 4, 16, cell)
            weights = bias.double().exp() * (bias > MASKED)
            # 12 窓分のパッチと CLS を、過不足なく数えている。
            for total in weights.sum(1).tolist():
                self.assertAlmostEqual(total, 12 * 256 + 1, places=1)

    def test_neighbour_index_points_at_the_right_cells(self) -> None:
        from adbench.pyramid_vit import neighbour_tables

        index, _ = neighbour_tables(3, 3, 16, 8)
        # 中央の窓(4)の最初の隣は左上の窓(0)、最後は右下の窓(8)。
        self.assertEqual(index[4, :4].tolist(), [0, 1, 2, 3])
        self.assertEqual(index[4, -4:].tolist(), [32, 33, 34, 35])

    def test_single_window_equals_full_attention(self) -> None:
        import torch
        from torch.nn import functional as F  # noqa: N812

        from adbench.pyramid_vit import build_pyramid_vit

        vit = _tiny_vit(depth=1)
        image = torch.rand(1, 3, 224, 224)
        with torch.no_grad():
            expected = F.normalize(vit.forward_features(image)[:, 1:], dim=-1)
            actual = build_pyramid_vit(vit, (16, 16), out_blocks=(0,))(image)
        self.assertLess((expected - actual).abs().max().item(), 1e-5)

    def test_output_is_in_grid_order(self) -> None:
        import torch

        from adbench.pyramid_vit import build_pyramid_vit

        model = build_pyramid_vit(_tiny_vit(), (32, 48), out_blocks=(1,))
        rows, cols = torch.meshgrid(torch.arange(32), torch.arange(48), indexing="ij")
        grid = (rows * 48 + cols)[None, None].expand(1, 24, -1, -1)
        restored = model.to_grid(model.to_windows(grid))
        self.assertEqual(restored[0, :, 0].tolist(), list(range(32 * 48)))

    def test_rejects_unsupported_input(self) -> None:
        from adbench.pyramid_vit import build_pyramid_vit

        with self.assertRaises(ValueError):
            build_pyramid_vit(_tiny_vit(), (30, 32), out_blocks=(1,))
        with self.assertRaises(ValueError):
            build_pyramid_vit(_tiny_vit(), (32, 32), out_blocks=(5,))


@unittest.skipUnless(
    _has("torch", "timm", "openvino", "nncf", "cv2"), "openvino / nncf / opencv が必要です"
)
class PyramidOpenvinoTest(unittest.TestCase):
    def test_quantization_transfers_to_a_larger_grid(self) -> None:
        import numpy as np
        import openvino as ov

        from adbench.pyramid_openvino import _quantize, _to_openvino, transfer_quantization
        from adbench.pyramid_vit import build_pyramid_vit

        def convert(grid: tuple[int, int]):
            return _to_openvino(build_pyramid_vit(_tiny_vit(), grid, out_blocks=(0, 1)), grid)

        rng = np.random.default_rng(0)
        small, large = convert((32, 32)), convert((32, 48))
        samples = [rng.normal(size=small.input().shape).astype(np.float32) for _ in range(3)]
        moved = transfer_quantization(small, _quantize(small, samples), large)
        kinds = {node.get_type_name() for node in moved.get_ops()}
        self.assertIn("FakeQuantize", kinds)
        image = rng.normal(size=large.input().shape).astype(np.float32)
        core = ov.Core()
        exact = core.compile_model(large, "CPU")(image)[0]
        quantized = core.compile_model(moved, "CPU")(image)[0]
        self.assertEqual(exact.shape, (2, 32 * 48, 24))
        self.assertGreater(float((exact * quantized).sum(-1).mean()), 0.98)

    def test_detector_finds_an_obvious_defect(self) -> None:
        import numpy as np
        import openvino as ov

        from adbench.pyramid_openvino import PyramidDetector, _to_openvino
        from adbench.pyramid_vit import build_pyramid_vit

        rng = np.random.default_rng(0)

        def good():
            return rng.integers(110, 130, (448, 448, 3), dtype=np.uint8)

        with tempfile.TemporaryDirectory() as folder:
            for name in ("fine", "global"):
                module = build_pyramid_vit(_tiny_vit(), (32, 32), out_blocks=(0, 1))
                ov.save_model(_to_openvino(module, (32, 32)), f"{folder}/{name}_f32.xml")
            detector = PyramidDetector(Path(folder), "f32", bank_size=200, threads=2)
            with self.assertRaises(RuntimeError):
                detector.predict(good())
            detector.fit([good] * 6)
            normal, _ = detector.predict(good())
            broken = good()
            broken[200:280, 60:140] = (255, 0, 0)
            score, heat = detector.predict(broken)
        self.assertGreater(score, normal)
        row, col = divmod(int(heat.argmax()), heat.shape[1])
        self.assertTrue(200 // 14 - 1 <= row <= 280 // 14 + 1)
        self.assertTrue(60 // 14 - 1 <= col <= 140 // 14 + 1)

    def test_k_center_keeps_rare_samples(self) -> None:
        import numpy as np

        from adbench.pyramid_openvino import k_center

        rng = np.random.default_rng(0)
        features = rng.normal(scale=0.01, size=(500, 24)).astype(np.float32)
        features[7] += 5
        chosen = k_center(features, 10)
        self.assertEqual(chosen.shape, (10, 24))
        self.assertTrue((chosen.mean(1) > 1).any())


if __name__ == "__main__":
    unittest.main()
