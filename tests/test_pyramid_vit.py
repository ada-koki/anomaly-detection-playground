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
    vit = VisionTransformer(
        img_size=img_size,
        patch_size=14,
        embed_dim=24,
        depth=depth,
        num_heads=2,
        num_classes=0,
        init_values=1.0,
        dynamic_img_size=True,
    )
    # 初期値のままだと、画像の違いが位置埋め込みに埋もれて欠陥を見分けられない。
    vit.patch_embed.proj.weight.data *= 20
    return vit.eval()


def _picture(height: int, width: int):
    import numpy as np

    return np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)


@unittest.skipUnless(_has("torch", "timm"), "torch / timm が必要です")
class PyramidVitTest(unittest.TestCase):
    def test_every_patch_is_counted_exactly_once(self) -> None:
        from adbench.pyramid_vit import MASKED, neighbour_tables

        for cell in (4, 8, 16):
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

        # 位置埋め込みの補間が起きない大きさで比べる（Anomalib は timm の補間を差し替える）。
        vit = _tiny_vit(depth=1, img_size=224)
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

    def test_staged_model_with_every_window_equals_the_full_model(self) -> None:
        import torch

        from adbench.pyramid_openvino import from_windows
        from adbench.pyramid_staged import build_staged_vit, window_order
        from adbench.pyramid_vit import build_pyramid_vit

        grid, image = (32, 48), torch.rand(1, 3, 448, 672)
        with torch.no_grad():
            full = build_pyramid_vit(_tiny_vit(3), grid, out_blocks=(1, 2))(image)
            early, late = build_staged_vit(_tiny_vit(3), grid, split=1, out_blocks=(1, 2))
            _, state, cls = early(image)
            order = [torch.from_numpy(part) for part in window_order(range(6), 6)]
            staged = late(state, cls, *order)
        for number in range(2):
            for channel in (0, 5):
                restored = from_windows(staged[number, ..., channel].numpy(), *grid)
                expected = full[number, :, channel].reshape(grid).numpy()
                self.assertLess(abs(restored - expected).max(), 1e-5)

    def test_focus_model_with_every_window_equals_the_full_model(self) -> None:
        import torch

        from adbench.pyramid_openvino import from_windows, preprocess, to_windows
        from adbench.pyramid_staged import build_focus_vit, split_pixels, window_order
        from adbench.pyramid_vit import build_pyramid_vit

        grid, picture = (32, 48), _picture(448, 672)
        image = torch.from_numpy(preprocess(picture, grid))
        with torch.no_grad():
            full = build_pyramid_vit(_tiny_vit(3), grid, out_blocks=(1, 2))(image)
            order = window_order(range(6), 6)
            inputs = [torch.from_numpy(p) for p in (*split_pixels(picture, *order[:2]), *order)]
            focus = build_focus_vit(_tiny_vit(3), grid, out_blocks=(1, 2))(*inputs)
        expected = full[1, :, 3].reshape(grid).numpy()
        actual = focus[1, ..., 3].numpy()
        self.assertLess(abs(from_windows(actual, *grid) - expected).max(), 1e-5)
        self.assertLess(abs(to_windows(expected) - actual).max(), 1e-5)

    def test_averaging_pixels_first_equals_averaging_embeddings(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        import torch

        from adbench.pyramid_openvino import preprocess
        from adbench.pyramid_staged import build_focus_vit, split_pixels, window_order
        from adbench.pyramid_vit import build_pyramid_vit

        grid, picture = (32, 48), _picture(448, 672)
        order = window_order([4, 1], 6)
        image = torch.from_numpy(preprocess(picture, grid))
        indices = [torch.from_numpy(part) for part in order]
        for cell in (4, 8, 16):
            with self.subTest(cell=cell), ThreadPoolExecutor(2) as pool, torch.no_grad():
                focus = build_focus_vit(_tiny_vit(3), grid, out_blocks=(1, 2), cell=cell)
                full = build_pyramid_vit(_tiny_vit(3), grid, out_blocks=(1, 2), cell=cell)
                pixels = split_pixels(picture, *order[:2], pool, cell)
                tokens = full.to_windows(full.patch(image)) + full.position
                expected = focus.late(tokens, full.cls, *indices)
                actual = focus(*(torch.from_numpy(part) for part in pixels), *indices)
                self.assertLess((expected - actual).abs().max().item(), 1e-4)

    def test_scout_with_every_cell_equals_full_attention(self) -> None:
        import torch
        from torch.nn import functional as F  # noqa: N812

        from adbench.pyramid_openvino import from_windows
        from adbench.pyramid_staged import build_scout_vit

        # 1 窓なら前半ブロックも通常の Attention と一致する。
        vit = _tiny_vit(depth=3, img_size=224)
        image = torch.rand(1, 3, 224, 224)
        with torch.no_grad():
            expected = F.normalize(vit.forward_features(image)[:, 1:], dim=-1)[0]
            early, late = build_scout_vit(vit, (16, 16), split=1, out_blocks=(1, 2))
            _, tokens, cls = early(image)
            actual = late(tokens, cls, torch.arange(16), torch.arange(0))
        self.assertEqual(actual.shape, (2, 256, 24))
        for channel in (0, 5):
            restored = from_windows(actual[1, :, channel].numpy(), 16, 16)
            wanted = expected[:, channel].reshape(16, 16).numpy()
            self.assertLess(abs(restored - wanted).max(), 1e-5)

    def test_scout_treats_a_uniform_cell_like_its_patches(self) -> None:
        import torch

        from adbench.pyramid_staged import build_scout_vit

        # 中身がすべて同じ区画は、まとめても、選んだ区画の結果を変えない。
        _, late = build_scout_vit(_tiny_vit(3), (16, 16), split=1, out_blocks=(1, 2))
        tokens = torch.rand(16, 1, 24).expand(-1, 16, -1).reshape(1, 256, 24)
        cls, cells = torch.rand(1, 1, 24), torch.arange(16)
        with torch.no_grad():
            full = late(tokens, cls, cells, cells[:0])
            part = late(tokens, cls, cells[:3], cells[3:])
        self.assertLess((full[:, :48] - part).abs().max().item(), 1e-5)

    def test_retraining_model_matches_the_exported_one(self) -> None:
        import torch

        from adbench.pyramid_staged import build_scout_vit
        from scripts.train_mixed_vit import MixedViT, cell_order

        vit = _tiny_vit(12, img_size=336)
        model, chosen = MixedViT(vit).eval(), torch.tensor([[2, 7, 30]])
        _, late = build_scout_vit(_tiny_vit(12), (16, 16), out_blocks=(7, 11), refined=vit)
        with torch.no_grad():
            early = model.early(torch.rand(1, 3, 336, 336))
            full = model.full(early)
            for expected, actual in zip(
                full, model.mixed(early, torch.arange(36)[None], 4), strict=True
            ):
                self.assertLess((expected - actual).abs().max().item(), 1e-5)
            tokens = early[0, 1:][cell_order(1).flatten()]
            rest = [number for number in range(36) if number not in chosen[0]]
            exported = late(tokens, early[:, :1], chosen[0], torch.tensor(rest))
            fine = cell_order(1)[chosen[0]].flatten()
            for expected, actual in zip(exported, model.mixed(early, chosen, 4), strict=True):
                self.assertLess((expected - actual[0, fine]).abs().max().item(), 1e-5)

    def test_scout_uses_retrained_weights_only_after_the_split(self) -> None:
        import torch

        from adbench.pyramid_staged import build_scout_vit

        vit, refined = _tiny_vit(3), _tiny_vit(3)
        with torch.no_grad():
            refined.blocks[2].mlp.fc1.weight.mul_(2)
        early, late = build_scout_vit(vit, (16, 16), split=1, out_blocks=(1, 2), refined=refined)
        self.assertIs(late.blocks[1], refined.blocks[2])
        self.assertIs(early.model.blocks[0].proj, vit.blocks[0].attn.proj)

    def test_scout_size_is_between_the_fine_and_whole_images(self) -> None:
        from adbench.pyramid_staged import scout_grid

        self.assertEqual(scout_grid((80, 80)), (48, 48))
        self.assertEqual(scout_grid((144, 192)), (64, 80))
        self.assertEqual(scout_grid((288, 224)), (96, 80))

    def test_staged_model_keeps_the_order_of_chosen_windows(self) -> None:
        from adbench.pyramid_staged import window_order

        chosen, rest, inverse = window_order([4, 1], 6)
        self.assertEqual(chosen.tolist(), [1, 4])
        self.assertEqual([[*chosen, *rest][i] for i in inverse], list(range(6)))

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

    def test_quantization_transfers_for_the_late_stage(self) -> None:
        import numpy as np
        import openvino as ov
        import torch

        from adbench.pyramid_openvino import _convert, _quantize, transfer_quantization
        from adbench.pyramid_staged import build_staged_vit, window_order

        rng = np.random.default_rng(0)

        def convert(grid: tuple[int, int], keep: int):
            _, late = build_staged_vit(_tiny_vit(3), grid, split=1, out_blocks=(1, 2))
            order = window_order(rng.permutation(late.windows)[:keep], late.windows)

            def sample():
                state = rng.normal(size=(late.windows, 256, 24)).astype(np.float32)
                return (state, state[:1, :1].copy(), *order)

            inputs = tuple(torch.from_numpy(part) for part in sample())
            return _convert(late, inputs), sample

        (small, small_sample), (large, large_sample) = convert((32, 48), 2), convert((48, 64), 5)
        quantized = _quantize(small, [small_sample() for _ in range(3)])
        moved = transfer_quantization(small, quantized, large)
        core, sample = ov.Core(), large_sample()
        exact = core.compile_model(large, "CPU")(sample)[0]
        actual = core.compile_model(moved, "CPU")(sample)[0]
        self.assertEqual(exact.shape, (2, 5, 256, 24))
        self.assertGreater(float((exact * actual).sum(-1).mean()), 0.98)

    def test_quantization_keeps_the_attention_bias_table(self) -> None:
        import numpy as np
        import openvino as ov
        import torch

        from adbench.pyramid_openvino import _convert, _quantize
        from adbench.pyramid_staged import build_focus_vit, split_pixels, window_order

        order = window_order([1, 4], 6)
        focus = build_focus_vit(_tiny_vit(3), (32, 48), out_blocks=(1, 2))
        inputs = (*split_pixels(_picture(448, 672), *order[:2]), *order)
        model = _convert(focus, tuple(torch.from_numpy(part) for part in inputs))
        quantized = _quantize(model, [inputs])
        expected = focus.late.fine_bias[torch.from_numpy(order[0])].numpy()
        tables = [
            node
            for node in quantized.get_ordered_ops()
            if node.get_type_name() == "Gather"
            and list(node.get_output_shape(0)) == list(expected.shape)
        ]
        self.assertTrue(tables)
        quantized.add_outputs(tables[0].output(0))
        actual = ov.Core().compile_model(quantized, "CPU")(inputs)[1]
        np.testing.assert_allclose(actual, expected, atol=1e-3)

    def _check_detector(self, folder: str) -> None:
        import numpy as np

        from adbench.pyramid_openvino import load_detector

        rng = np.random.default_rng(0)

        # fit が画像を読む回数に結果が左右されないよう、先に作っておく。
        *images, normal_image, broken = (
            rng.integers(110, 130, (448, 448, 3), dtype=np.uint8) for _ in range(8)
        )
        good = [lambda image=image: image for image in images]
        detector = load_detector(Path(folder), "f32", bank_size=1000, threads=2)
        with self.assertRaises(RuntimeError):
            detector.predict(normal_image)
        with self.assertRaises(ValueError):
            detector.fit(good[:1])
        detector.fit(good)
        normal, _ = detector.predict(normal_image)
        broken[200:280, 60:140] = (255, 0, 0)
        score, heat = detector.predict(broken)
        self.assertGreater(score, normal)
        row, col = divmod(int(heat.argmax()), heat.shape[1])
        self.assertTrue(200 // 14 - 1 <= row <= 280 // 14 + 1)
        self.assertTrue(60 // 14 - 1 <= col <= 140 // 14 + 1)

    def test_full_detector_finds_an_obvious_defect(self) -> None:
        import openvino as ov

        from adbench.pyramid_openvino import _to_openvino
        from adbench.pyramid_vit import build_pyramid_vit

        with tempfile.TemporaryDirectory() as folder:
            for name in ("fine", "global"):
                module = build_pyramid_vit(_tiny_vit(), (32, 32), out_blocks=(0, 1))
                ov.save_model(_to_openvino(module, (32, 32)), f"{folder}/{name}_f32.xml")
            self._check_detector(folder)

    def test_staged_detector_finds_an_obvious_defect(self) -> None:
        import openvino as ov
        import torch

        from adbench.pyramid_openvino import _convert, _to_openvino
        from adbench.pyramid_staged import build_staged_vit, window_order
        from adbench.pyramid_vit import build_pyramid_vit

        grid = (32, 32)
        early, late = build_staged_vit(_tiny_vit(3), grid, split=1, out_blocks=(1, 2))
        order = [torch.from_numpy(part) for part in window_order([0], 4)]
        state = torch.rand(4, 256, 24)
        whole = build_pyramid_vit(_tiny_vit(3), grid, out_blocks=(1, 2))
        models = {
            "early": _to_openvino(early, grid),
            "late": _convert(late, (state, state[:1, :1], *order)),
            "global": _to_openvino(whole, grid),
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, model in models.items():
                ov.save_model(model, f"{folder}/{name}_f32.xml")
            self._check_detector(folder)

    def test_focus_detector_finds_an_obvious_defect(self) -> None:
        import openvino as ov
        import torch

        from adbench.pyramid_openvino import GRID_INFO, _convert, _to_openvino, load_detector
        from adbench.pyramid_staged import (
            build_focus_vit,
            build_scout_vit,
            split_pixels,
            window_order,
        )
        from adbench.pyramid_vit import build_pyramid_vit

        grid = (32, 32)

        def partial(chosen: list[int], cell: int):
            order = window_order(chosen, 4)
            inputs = (*split_pixels(_picture(448, 448), *order[:2], cell=cell), *order)
            model = build_focus_vit(_tiny_vit(3), grid, out_blocks=(1, 2), cell=cell)
            return _convert(model, tuple(torch.from_numpy(part) for part in inputs))

        whole = _to_openvino(build_pyramid_vit(_tiny_vit(3), grid, out_blocks=(1, 2)), grid)
        early, late = build_scout_vit(_tiny_vit(3), grid, split=1, out_blocks=(1, 2))
        tokens, cells = torch.rand(4, 256, 24), torch.arange(64)
        refine = _convert(late, (tokens, tokens[:1, :1], cells[:10], cells[10:]))
        cases = {
            "縮小画像を全部計算": {"scout": whole, "focus": partial([0], 4)},
            "縮小画像を一部だけ細かく計算": {
                "scout": _to_openvino(early, grid),
                "refine": refine,
                "focus": partial([0], 16),
            },
        }
        for name, models in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                models["global"] = whole
                for key, model in models.items():
                    ov.save_model(model, f"{folder}/{key}_f32.xml")
                with self.assertRaisesRegex(ValueError, "export"):
                    load_detector(Path(folder), "f32")
                for key in ("scout", "focus"):
                    model = models[key].clone()
                    model.set_rt_info("32 32", GRID_INFO)
                    ov.save_model(model, f"{folder}/{key}_f32.xml")
                self._check_detector(folder)

    def test_refined_cells_return_to_their_place(self) -> None:
        from types import SimpleNamespace

        import numpy as np

        from adbench.pyramid_openvino import CELL, FocusDetector, Parts, to_windows

        place = np.arange(32 * 48, dtype=np.float32).reshape(32, 48)
        cells = to_windows(place).reshape(-1, CELL**2)
        early = np.zeros((32, 48), dtype=np.float32)
        early[8:12, 20:24] = 90000  # 選ばれるはずの区画
        scores = {
            "scout": to_windows(early).reshape(1, -1),
            "refine": lambda chosen: cells[chosen],
        }
        picked = []

        def refine(tokens, cls, chosen):
            picked.extend(chosen)
            return np.zeros((2, 16, 24)), chosen

        detector = SimpleNamespace(
            refines=True,
            grids={"scout": (32, 48)},
            cells=Parts(1, 96, CELL),
            _timed=lambda _, function: function(),
            _scout=lambda _: (None, None, None),
            _refine=refine,
            _score=lambda name, _: (
                scores["scout"] if name == "scout" else scores["refine"](picked)
            ),
        )
        result = FocusDetector._scout_map(detector, None, np.full((16, 16), -1, np.float32))
        # 選んだ区画は、前半 1 ブロックと後半 2 ブロックの平均になる。
        np.testing.assert_allclose(result[8:12, 20:24], (90000 + 2 * place[8:12, 20:24]) / 3)
        result[8:12, 20:24] = -1
        self.assertEqual(result.min(), result.max())

    def test_top_means_follow_the_area(self) -> None:
        import numpy as np

        from adbench.pyramid_openvino import top_means

        values = np.arange(100, dtype=np.float32).reshape(10, 10)
        self.assertEqual(top_means(values, (0.001, 0.02, 0.1)).tolist(), [99, 98.5, 94.5])

    def test_refined_scores_return_to_their_place(self) -> None:
        from types import SimpleNamespace

        import numpy as np
        import torch

        from adbench.pyramid_openvino import FocusDetector, Parts
        from adbench.pyramid_vit import build_pyramid_vit

        place = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
        for cell in (4, 8, 16):
            model = build_pyramid_vit(_tiny_vit(1), (32, 32), out_blocks=(0,), cell=cell)
            tokens = model.to_windows(torch.from_numpy(place)[None, None].expand(1, 24, -1, -1))
            scores = tokens[1:2, :, 0].numpy()
            detector = SimpleNamespace(
                windows=Parts(1, 4, cell),
                grids={"fine": (32, 32)},
                own=256,
                timings={"focus": 0, "search_focus": 0},
                select=lambda *_: [[1]],
                _focus=lambda *_: (None, [1]),
                _timed=lambda _, function: function(),
                _score=lambda *_, scores=scores: scores,
            )
            fine = FocusDetector._look_closer(detector, None, np.zeros((16, 16), np.float32))
            np.testing.assert_array_equal(fine[:16, 16:], place[:16, 16:])
            self.assertEqual(float(abs(fine[16:]).max()), 0)

    def test_focus_selection_follows_detail(self) -> None:
        from types import SimpleNamespace

        import numpy as np

        from adbench.pyramid_openvino import FocusDetector, Parts

        coarse = np.zeros((48, 64), dtype=np.float32)
        coarse[20:28, 20:28] = 5  # 窓 5
        coarse[40:46, 50:60] = 3  # 窓 11

        def chosen(detail):
            detector = SimpleNamespace(windows=Parts(2, 12, 16), detail=detail)
            return [group.tolist() for group in FocusDetector.select(detector, coarse)]

        self.assertEqual(chosen(1), [[5, 11]])
        self.assertEqual(len(chosen(3)), 3)
        self.assertEqual(sorted(sum(chosen(99), [])), list(range(12)))

    def test_usual_distance_is_learned_per_reference(self) -> None:
        import numpy as np

        from adbench.pyramid_openvino import usual_distance

        rng = np.random.default_rng(0)
        index = np.repeat([[0, 1]], 5000, axis=1).reshape(1, -1)
        distance = np.where(index == 0, 0.1, 0.4) + rng.normal(scale=0.01, size=index.shape)
        mean, std = usual_distance(distance, index, 3)
        np.testing.assert_allclose(mean[0], [0.1, 0.4, 0.25], atol=0.01)
        # 良品が 1 つも来なかった見本は、全体の値をそのまま使う。
        self.assertAlmostEqual(float(std[0, 2]), float(distance.std()), places=4)
        self.assertLess(std[0, 0], std[0, 2])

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
