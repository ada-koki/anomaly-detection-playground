"""AnomalyDINO 対応と論文比較用メトリクスのテスト。"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from unittest import mock

from adbench.protocol import ProtocolError, load_protocol, protocol_from_dict, protocol_to_dict

_ROOT = Path(__file__).resolve().parents[1]


def _has(*names: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in names)


class ProtocolTest(unittest.TestCase):
    def test_paper_protocols_round_trip(self) -> None:
        for name in ("mvtec_ad_anomaly_dino_paper", "visa_anomaly_dino_paper"):
            protocol = load_protocol(_ROOT / "configs" / "protocols" / f"{name}.json")
            self.assertEqual(protocol_from_dict(protocol_to_dict(protocol)), protocol)
            self.assertEqual(protocol.val_split_mode, "same_as_test")

    def test_dino_fields_are_rejected_for_other_models(self) -> None:
        protocol = load_protocol(
            _ROOT / "configs" / "protocols" / "mvtec_ad_anomaly_dino_paper.json"
        )
        data = protocol_to_dict(protocol)
        data["models"]["padim"] = {"keep_aspect": True}
        with self.assertRaises(ProtocolError):
            protocol_from_dict(data)

    def test_cli_resolves_masking_per_category(self) -> None:
        from scripts.run_anomalib import parse_and_resolve

        path = str(_ROOT / "configs" / "protocols" / "mvtec_ad_anomaly_dino_paper.json")
        for category, expected in (("screw", True), ("bottle", False)):
            args, *_ = parse_and_resolve(
                ["--protocol", path, "--model", "anomaly_dino", "--category", category]
            )
            self.assertEqual(args.masking, expected)
            self.assertEqual(args.image_size, 448)


@unittest.skipUnless(_has("numpy", "scipy", "sklearn"), "numpy / scipy / scikit-learn が必要です")
class PaperMetricsTest(unittest.TestCase):
    def test_matches_sklearn_with_ties(self) -> None:
        import numpy as np
        from sklearn.metrics import average_precision_score, precision_recall_curve

        from adbench.paper_metrics import pixel_metrics, ranking_metrics

        rng = np.random.default_rng(0)
        masks = [np.zeros((40, 40), dtype=np.uint8) for _ in range(3)]
        masks[0][3:9, 4:20] = 1
        masks[1][30:35, 30:33] = 1
        target = np.concatenate([m.reshape(-1) for m in masks])
        scores = np.round(rng.normal(size=target.size) + target, 1).astype(np.float32)
        precision, recall, _ = precision_recall_curve(target, scores)
        f1 = np.max(2 * precision * recall / np.maximum(precision + recall, 1e-12))
        ap = average_precision_score(target, scores)
        for result in (ranking_metrics(scores, target), pixel_metrics(scores, masks)):
            self.assertAlmostEqual(result["ap"], ap, places=7)
            self.assertAlmostEqual(result["f1max"], f1, places=7)

    def test_aupro_matches_threshold_sweep(self) -> None:
        import numpy as np
        from scipy.ndimage import label

        from adbench.paper_metrics import pixel_metrics

        rng = np.random.default_rng(1)
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[2:4, 2:4] = 1
        mask[4, 4] = 1  # 斜め隣接は同じ成分
        mask[15:25, 10:22] = 1
        scores = np.round(rng.normal(size=mask.shape) + mask, 1).astype(np.float32)
        labelled, count = label(mask, structure=np.ones((3, 3)))
        self.assertEqual(count, 2)
        fpr, pro = [0.0], [0.0]
        for threshold in np.unique(scores)[::-1]:
            hit = scores >= threshold
            fpr.append(hit[mask == 0].mean())
            pro.append(np.mean([hit[labelled == i].mean() for i in (1, 2)]))
        grid = np.unique(np.concatenate((np.array(fpr), [0.3])))
        grid = grid[grid <= 0.3]
        # 同じ FPR に複数点がある場合も正しく積分するため、元の折れ線で台形和を取る。
        area = sum(
            (min(b, 0.3) - a) * (p + (p + (q - p) * (min(b, 0.3) - a) / (b - a))) / 2
            for a, b, p, q in zip(fpr, fpr[1:], pro, pro[1:])
            if a < 0.3 and b > a
        )
        result = pixel_metrics(scores.reshape(-1), [mask])
        self.assertEqual(result["region_count"], 2)
        self.assertAlmostEqual(result["aupro"], area / 0.3, places=9)

    def test_perfect_map_and_no_defect(self) -> None:
        import numpy as np

        from adbench.paper_metrics import pixel_metrics

        mask = np.zeros((10, 10), dtype=np.uint8)
        self.assertIsNone(pixel_metrics(mask.reshape(-1), [mask])["aupro"])
        mask[2:4, 2:4] = 1
        result = pixel_metrics(mask.reshape(-1).astype("float32"), [mask])
        self.assertEqual((result["ap"], result["f1max"]), (1.0, 1.0))
        self.assertAlmostEqual(result["aupro"], 1.0)


@unittest.skipUnless(_has("torch", "anomalib", "timm"), "torch / anomalib / timm が必要です")
class ChunkedModelTest(unittest.TestCase):
    def test_matches_original_anomalib_model(self) -> None:
        import timm
        import torch
        from anomalib.models.image.anomaly_dino.torch_model import AnomalyDINOModel

        from adbench.anomaly_dino import make_anomaly_dino

        original_create = timm.create_model

        def without_weights(*args, **kwargs):
            kwargs["pretrained"] = False
            return original_create(*args, **kwargs)

        torch.manual_seed(0)
        with mock.patch("timm.create_model", without_weights):
            module = make_anomaly_dino(image_size=70, num_neighbours=3, bank_chunk_rows=7)
        model = module.model
        train = torch.rand(2, 3, 70, 70)
        test = torch.rand(2, 3, 73, 70)
        model.train()
        model.feature_encoder.eval()
        model(train)
        model.fit()
        model.eval()
        with torch.inference_mode():
            chunked = model(test)
            model.__class__ = AnomalyDINOModel
            expected = model(test)
        torch.testing.assert_close(chunked.pred_score, expected.pred_score, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(chunked.anomaly_map, expected.anomaly_map, atol=1e-5, rtol=1e-5)

    def test_tiles_are_restored_to_grid_order(self) -> None:
        import torch

        from adbench.anomaly_dino import tiled_patch_features

        def extract(tile):  # 各パッチの平均値を特徴とみなす
            return torch.nn.functional.avg_pool2d(tile, 2).flatten(2).transpose(1, 2)

        image = torch.rand(2, 3, 10, 14)
        tiled = tiled_patch_features(extract, image, patch=2, tile_patches=3)
        torch.testing.assert_close(tiled, extract(image))

    def test_bf16_search_matches_exact(self) -> None:
        import torch
        from torch.nn import functional as F  # noqa: N812

        from adbench.anomaly_dino import (
            nearest_cosine_distances,
            nearest_cosine_distances_bf16,
        )

        torch.manual_seed(0)
        bank = F.normalize(torch.randn(500, 64), dim=1)
        query = F.normalize(bank[:40] + 0.02 * torch.randn(40, 64), dim=1)
        fast = nearest_cosine_distances_bf16(query, bank, bank.bfloat16(), 50, 16)
        torch.testing.assert_close(
            fast, nearest_cosine_distances(query, bank, 1), atol=1e-5, rtol=0
        )


@unittest.skipUnless(_has("torch", "timm"), "torch / timm が必要です")
class HierarchicalAttentionTest(unittest.TestCase):
    def test_equals_exact_when_far_cells_are_constant(self) -> None:
        import torch
        from torch.nn import functional as F  # noqa: N812

        from adbench.hierarchical_attention import (
            HierarchicalConfig,
            build_plan,
            hierarchical_attention,
        )

        torch.manual_seed(0)
        grid = (10, 13)  # stride で割り切れない端のセルも含む
        cells = torch.randn(2, 3, 4, 2, 8)
        fine = cells.repeat_interleave(4, 1).repeat_interleave(4, 2)
        fine = fine[:, : grid[0], : grid[1]].reshape(2, -1, 2, 8)
        key, value = torch.cat((torch.randn(2, 1, 2, 8), fine), dim=1)
        query = torch.randn(131, 2, 8)
        far = cells.reshape(2, -1, 2, 8)
        plan = build_plan(grid, 1, HierarchicalConfig(4, 0, 4))
        out = hierarchical_attention(query, key, value, far[0], far[1], 1, plan)
        expected = F.scaled_dot_product_attention(
            *(item.transpose(0, 1) for item in (query, key, value))
        ).transpose(0, 1)
        torch.testing.assert_close(out, expected)

    def test_vit_patch_and_pair_count(self) -> None:
        import timm
        import torch

        from adbench.hierarchical_attention import (
            HierarchicalConfig,
            apply_hierarchical_attention,
            attention_pairs,
        )

        config = HierarchicalConfig(16, 8, 4)
        vit = timm.create_model(
            "vit_small_patch14_dinov2", pretrained=False, dynamic_img_size=True, depth=2
        ).eval()
        image = torch.rand(2, 3, 14 * 9, 14 * 12)
        with torch.inference_mode():
            expected = vit.forward_features(image)
            actual = apply_hierarchical_attention(vit, config).forward_features(image)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        exact, approx = attention_pairs((139, 185), config)
        self.assertLess(approx * 8, exact)

    def test_invalid_config(self) -> None:
        from adbench.hierarchical_attention import HierarchicalConfig

        with self.assertRaises(ValueError):
            HierarchicalConfig(16, 6, 4)


if __name__ == "__main__":
    unittest.main()
