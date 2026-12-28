"""3 段階 Attention ViT の OpenVINO 変換・int8 量子化と、異常検知器。

精度の要点（検証記録 dinov2_highres を参照）:

- 高解像度の特徴だけでは大域的な異常（部品の入れ違いなど）に弱くなるため、
  448px に縮小した全体画像の特徴（通常の Attention）を必ず併用する。
- ブロック 10 と 12（1 始まり）の距離を、良品で標準化してから平均する。
- 良品のメモリバンクは k-center で代表点に絞る。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PATCH = 14
GLOBAL_GRID = (32, 32)
OUT_BLOCKS = (9, 11)
CALIBRATION_GRID = (80, 80)


def _to_openvino(module: Any, grid: tuple[int, int]) -> Any:
    import openvino as ov
    import torch

    shape = (1, 3, grid[0] * PATCH, grid[1] * PATCH)
    with torch.no_grad():
        exported = torch.export.export(module, (torch.rand(shape),), strict=False)
    model = ov.convert_model(exported)
    model.reshape(list(shape))
    return model


def _keep_float(node: Any) -> bool:
    """量子化から外すノードか。畳み込みと、重みを持たない行列積（Attention）が対象。"""
    if node.get_type_name() == "Convolution":
        return True
    if node.get_type_name() != "MatMul":
        return False
    source = node.input_value(1).get_node()
    while source.get_type_name() in {"Convert", "Transpose", "Reshape", "Multiply"}:
        source = source.input_value(0).get_node()
    return source.get_type_name() != "Constant"


def _quantize(model: Any, samples: Sequence[Any]) -> Any:
    import nncf
    from nncf.quantization.advanced_parameters import AdvancedQuantizationParameters

    ignored = [node.get_friendly_name() for node in model.get_ops() if _keep_float(node)]
    return nncf.quantize(
        model,
        nncf.Dataset(list(samples)),
        model_type=nncf.ModelType.TRANSFORMER,
        subset_size=len(samples),
        ignored_scope=nncf.IgnoredScope(names=ignored),
        # バイアス補正はこの構造では効果がなく、計算だけが重い。
        advanced_parameters=AdvancedQuantizationParameters(disable_bias_correction=True),
    )


def transfer_quantization(small: Any, small_int8: Any, large: Any) -> Any:
    """小さい格子で求めた量子化を、同じ構造の大きい格子のモデルへ移す。

    格子によって変わる定数（位置埋め込み・参照表・reshape の形）だけを入れ替える。
    大きい格子で直接量子化すると、統計収集に数十 GB のメモリが要るため。
    """
    import numpy as np
    import openvino as ov
    from openvino import opset13

    def constants(model: Any) -> list[Any]:
        return [n for n in model.get_ordered_ops() if n.get_type_name() == "Constant"]

    # 定数の名前は変換のたびに変わりうるので、2つの変換結果は並び順で対応づける。
    before, after = small.get_ordered_ops(), large.get_ordered_ops()
    if [node.get_type_name() for node in before] != [node.get_type_name() for node in after]:
        raise ValueError("2つのモデルの構造が一致しません")
    result = small_int8.clone()
    current = {node.get_friendly_name(): node for node in constants(result)}
    for old_node, new_node in zip(constants(small), constants(large), strict=True):
        old, new = old_node.get_data(), new_node.get_data()
        if old.shape == new.shape and np.array_equal(old, new):
            continue
        name = old_node.get_friendly_name()
        if name not in current:
            raise ValueError(f"量子化済みモデルに定数 {name} が見つかりません")
        replacement = opset13.constant(new, dtype=old_node.get_element_type())
        current[name].output(0).replace(replacement.output(0))
    result.get_parameters()[0].set_partial_shape(
        ov.PartialShape(list(large.input().shape))
    )
    result.validate_nodes_and_infer_types()
    return result


def export_models(
    output: Path,
    grid: tuple[int, int],
    calibration_images: Sequence[Any],
    *,
    encoder: str = "vit_small_patch14_dinov2",
    cell: int = 4,
) -> None:
    """高解像度用と全体用のモデルを float32 / int8 で保存する。"""
    import openvino as ov
    import timm
    import torch
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    from .pyramid_vit import build_pyramid_vit

    def vit(**kwargs: Any) -> Any:
        return timm.create_model(encoder, pretrained=True, **kwargs).eval()

    class GlobalViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vit = vit(img_size=GLOBAL_GRID[0] * PATCH)

        def forward(self, image: Any) -> Any:
            features = self.vit.forward_intermediates(
                image,
                indices=list(OUT_BLOCKS),
                norm=True,
                output_fmt="NLC",
                intermediates_only=True,
            )
            return F.normalize(torch.cat(features, dim=0), dim=-1)

    output.mkdir(parents=True, exist_ok=True)

    def calibration(size: tuple[int, int]) -> list[Any]:
        return [preprocess(image, size) for image in calibration_images]

    small = _to_openvino(
        build_pyramid_vit(vit(dynamic_img_size=True), CALIBRATION_GRID, cell=cell),
        CALIBRATION_GRID,
    )
    small_int8 = _quantize(small, calibration(CALIBRATION_GRID))
    large = _to_openvino(
        build_pyramid_vit(vit(dynamic_img_size=True), grid, cell=cell), grid
    )
    whole = _to_openvino(GlobalViT().eval(), GLOBAL_GRID)
    for name, model in (
        ("fine_f32", large),
        ("fine_int8", transfer_quantization(small, small_int8, large)),
        ("global_f32", whole),
        ("global_int8", _quantize(whole, calibration(GLOBAL_GRID))),
    ):
        ov.save_model(model, str(output / f"{name}.xml"), compress_to_fp16=False)


def preprocess(image: Any, grid: tuple[int, int]) -> Any:
    """BGR uint8 画像を、格子に合う大きさの正規化済み入力へ変換する。"""
    import cv2
    import numpy as np

    size = (grid[1] * PATCH, grid[0] * PATCH)
    shrink = size[1] < image.shape[0]
    if (image.shape[1], image.shape[0]) != size:
        image = cv2.resize(
            image, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC
        )
    # blobFromImage は float32 への変換・BGR→RGB・CHW 化をまとめて行う。
    blob = cv2.dnn.blobFromImage(image, 1 / 255.0, swapRB=True)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    blob -= mean
    blob /= std
    return blob


def k_center(features: Any, count: int, seed: int = 0) -> Any:
    """無作為射影した空間の貪欲 k-center で代表点を選ぶ。"""
    import numpy as np

    if len(features) <= count:
        return features
    rng = np.random.default_rng(seed)
    projected = features @ rng.normal(size=(features.shape[1], 64)).astype(np.float32) / 8
    norms = (projected**2).sum(1)
    chosen = [int(rng.integers(len(features)))]
    distance = np.full(len(features), np.inf, dtype=np.float32)
    for _ in range(count - 1):
        last = chosen[-1]
        # ||x - c||^2 を行列積で求める（要素ごとの差を取るより大幅に速い）。
        to_last = norms + norms[last] - 2 * (projected @ projected[last])
        np.minimum(distance, to_last, out=distance)
        chosen.append(int(distance.argmax()))
    return features[chosen]


@dataclass
class PyramidDetector:
    """良品だけで登録し、画像ごとの異常マップとスコアを返す検知器。"""

    model_dir: Path
    precision: str = "int8"
    bank_size: int = 5000
    threads: int = 0
    timings: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        import openvino as ov

        self._core = ov.Core()
        self._config = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "f32",
        }
        if self.threads:
            self._config["INFERENCE_NUM_THREADS"] = self.threads
        self._models = {}
        for name in ("fine", "global"):
            path = Path(self.model_dir) / f"{name}_{self.precision}.xml"
            self._models[name] = self._core.compile_model(str(path), "CPU", self._config)
        shape = self._models["fine"].input().shape
        self.grids = {
            "fine": (shape[2] // PATCH, shape[3] // PATCH),
            "global": GLOBAL_GRID,
        }
        self._search: dict[str, Any] = {}
        self._stats: dict[str, Any] = {}

    def _timed(self, name: str, function: Callable[[], Any]) -> Any:
        start = time.perf_counter()
        result = function()
        self.timings[name] = time.perf_counter() - start
        return result

    def features(self, image: Any) -> dict[str, Any]:
        inputs = self._timed(
            "preprocess",
            lambda: {name: preprocess(image, grid) for name, grid in self.grids.items()},
        )
        return {
            name: self._timed(name, lambda name=name: self._models[name](inputs[name])[0])
            for name in self.grids
        }

    def _build_search(self, bank: Any, patches: int) -> Any:
        """``1 - max(q・bank)`` を返す小さな OpenVINO モデルを作る。"""
        import numpy as np
        import openvino as ov
        from openvino import opset13 as op

        layers, _, dim = bank.shape
        query = op.parameter([layers, patches, dim], np.float32)
        left, right = query, op.constant(bank.astype(np.float32))
        if self.precision == "int8":
            limit = float(np.abs(bank).max())

            def fake(node: Any, bound: float) -> Any:
                low, high = np.float32(-bound), np.float32(bound)
                return op.fake_quantize(node, low, high, low, high, 255)

            left, right = fake(left, limit), fake(right, limit)
        similarity = op.matmul(left, right, False, True)
        best = op.reduce_max(similarity, op.constant(np.array([2])), False)
        distance = op.subtract(op.constant(np.float32(1.0)), best)
        model = ov.Model([distance], [query])
        return self._core.compile_model(model, "CPU", self._config)

    def fit(self, images: Sequence[Callable[[], Any]], per_image: int = 1000) -> None:
        """良品画像から見本を作る。5枚に1枚は見本に使わず、標準化に使う。

        Args:
            images: 呼ぶと BGR uint8 画像を返す関数の列（2枚以上）。
            per_image: 1画像・1ブロックから候補に取るパッチ数。
        """
        import numpy as np

        if len(images) < 2:
            raise ValueError("良品画像は2枚以上必要です")
        rng = np.random.default_rng(0)
        candidates: dict[str, list[Any]] = {name: [] for name in self.grids}
        held_out = []
        for number, load in enumerate(images):
            features = self.features(load())
            if number % 5 == 1:
                held_out.append(load)
                continue
            for name, value in features.items():
                count = min(per_image, value.shape[1])
                rows = rng.permutation(value.shape[1])[:count]
                candidates[name].append(value[:, rows].copy())
        for name, parts in candidates.items():
            merged = np.concatenate(parts, axis=1)
            bank = np.stack([k_center(layer, self.bank_size) for layer in merged])
            grid = self.grids[name]
            self._search[name] = self._build_search(bank, grid[0] * grid[1])
        distances: dict[str, list[Any]] = {name: [] for name in self.grids}
        for load in held_out:
            for name, value in self._distances(load()).items():
                distances[name].append(value)
        for name, values in distances.items():
            stacked = np.stack(values)
            self._stats[name] = (
                stacked.mean(axis=(0, 2), keepdims=True)[0],
                stacked.std(axis=(0, 2), keepdims=True)[0],
            )

    def _distances(self, image: Any) -> dict[str, Any]:
        return {
            name: self._timed(
                f"search_{name}", lambda name=name, value=value: self._search[name](value)[0]
            ).copy()
            for name, value in self.features(image).items()
        }

    def predict(self, image: Any) -> tuple[float, Any]:
        """``(画像スコア, パッチ格子の異常マップ)`` を返す。"""
        import cv2
        import numpy as np

        if not self._search:
            raise RuntimeError("先に fit で良品を登録してください")
        distances = self._distances(image)

        def fuse() -> tuple[float, Any]:
            maps = []
            for name, value in distances.items():
                mean, std = self._stats[name]
                fused = ((value - mean) / std).mean(axis=0).reshape(self.grids[name])
                maps.append(
                    cv2.resize(
                        fused.astype(np.float32),
                        self.grids["fine"][::-1],
                        interpolation=cv2.INTER_LINEAR,
                    )
                )
            result = sum(maps) / len(maps)
            top = max(1, result.size // 100)
            return float(np.partition(result.reshape(-1), -top)[-top:].mean()), result

        return self._timed("fuse", fuse)
