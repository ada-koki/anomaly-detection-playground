"""3 段階 Attention ViT の OpenVINO 変換・int8 量子化と、異常検知器。

精度の要点（検証記録 dinov2_highres を参照）:

- 高解像度の特徴だけでは大域的な異常（部品の入れ違いなど）に弱くなるため、
  448px に縮小した全体画像の特徴（通常の Attention）を必ず併用する。
- ブロックごと（全体画像は 10・12、縮小画像と元の大きさは 4・8・12。1 始まり）の
  距離を、良品で標準化してから平均する。
- 良品のメモリバンクは k-center で代表点に絞る。
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

PATCH = 14
GLOBAL_GRID = (32, 32)
OUT_BLOCKS = (9, 11)
FOCUS_BLOCKS = (3, 7, 11)
GRID_INFO = ["pyramid", "grid"]
MAX_CANDIDATES = 40_000
PRIOR_PATCHES = 20
# 良品の登録で、1 つの窓を合計で何枚分計算するか。
WINDOW_VIEWS = 40
# 縮小画像の後半ブロックで、細かく計算するかどうかを決める区画の一辺（パッチ数）。
CELL = 4
CALIBRATION_GRID = (80, 80)


def _convert(module: Any, inputs: tuple[Any, ...]) -> Any:
    import openvino as ov
    import torch

    with torch.no_grad():
        exported = torch.export.export(module, inputs, strict=False)
    model = ov.convert_model(exported)
    model.reshape({number: list(value.shape) for number, value in enumerate(inputs)})
    return model


def _to_openvino(module: Any, grid: tuple[int, int]) -> Any:
    import torch

    return _convert(module, (torch.rand(1, 3, grid[0] * PATCH, grid[1] * PATCH),))


def _keep_float(node: Any) -> bool:
    """量子化から外すノードか。

    畳み込みと、重みを持たない行列積（Attention）のほか、定数の表を引く Gather も外す。
    参照しない所を -10000 で表すバイアスの表は、8 bit に丸めるとほかの値が 0 になるため。
    """
    if node.get_type_name() in {"Convolution", "Gather"}:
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
    current = {node.get_friendly_name(): node for node in result.get_ops()}
    for old_node, new_node in zip(constants(small), constants(large), strict=True):
        old, new = old_node.get_data(), new_node.get_data()
        if old.shape == new.shape and np.array_equal(old, new):
            continue
        replacement = opset13.constant(new, dtype=old_node.get_element_type())
        # 量子化の過程で等しい定数は 1 つにまとめられるため、使う側の入力ごとに差し替える。
        for target in old_node.output(0).get_target_inputs():
            name = target.get_node().get_friendly_name()
            if name not in current:
                raise ValueError(f"量子化済みモデルに演算 {name} が見つかりません")
            current[name].input(target.get_index()).replace_source_output(
                replacement.output(0)
            )
    for parameter, reference in zip(result.get_parameters(), large.inputs, strict=True):
        parameter.set_partial_shape(ov.PartialShape(list(reference.shape)))
    result.validate_nodes_and_infer_types()
    return result


def export_models(
    output: Path,
    grid: tuple[int, int],
    calibration_images: Sequence[Any],
    *,
    encoder: str = "vit_small_patch14_dinov2",
    keep: float = 0.1,
    split: int = 4,
    scout: bool = True,
    scout_keep: float | None = None,
    scout_weights: Path | None = None,
    cell: int = 16,
) -> None:
    """高解像度用と全体用のモデルを float32 / int8 で保存する。

    ``keep`` は詳細に計算する窓の割合。1 なら全窓を計算する ``fine`` を作る。
    1 未満なら、窓を選ぶモデルと、選んだ窓だけを計算するモデルの組を作る。

    ``scout_keep`` は、縮小画像の後半ブロックで細かく計算する区画（4×4 パッチ）の割合。
    1 なら、後半ブロックでも全パッチを計算する。``scout_weights`` は、そこに使う再学習済みの
    重み（``scripts/train_mixed_vit.py`` の出力）で、省くと元の DINOv2 の重みを使う。
    ``scout_keep`` を省くと、再学習済みの重みがあれば 0.15、なければ 1 にする。
    ``cell`` は、元の大きさのモデルで、選ばなかった窓をまとめる区画の一辺（パッチ数）。

    - ``scout=True``: 縮小画像を計算する ``scout``（``scout_keep`` が 1 未満なら、続きの
      ``refine`` も）と、選んだ窓を元の大きさで計算する ``focus``
    - ``scout=False``: 元の大きさで ``split`` ブロック計算する ``early`` と、続きの ``late``
    """
    import openvino as ov
    import timm
    import torch
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    from .pyramid_staged import scout_grid
    from .pyramid_vit import build_pyramid_vit

    if scout_keep is None:
        scout_keep = 1 if scout_weights is None else 0.15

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

    def staged(size: tuple[int, int]) -> tuple[Any, Any]:
        from .pyramid_staged import build_staged_vit, window_order

        early, late = build_staged_vit(
            vit(dynamic_img_size=True), size, split=split, out_blocks=OUT_BLOCKS
        )
        windows = late.windows
        order = window_order(range(math.ceil(windows * keep)), windows)
        state = torch.rand(windows, late.own, early.model.norm.normalized_shape[0])
        inputs = (state, state[:1, :1], *(torch.from_numpy(part) for part in order))
        return _to_openvino(early, size), _convert(late, inputs)

    def late_samples(early: Any, late: Any, images: list[Any]) -> list[Any]:
        import numpy as np

        from .pyramid_staged import window_order

        compiled = ov.compile_model(early, "CPU")
        rng = np.random.default_rng(0)
        windows, chosen = late.input(0).shape[0], late.input(2).shape[0]
        samples = []
        for image in images:
            _, state, cls = compiled(image).values()
            order = window_order(rng.permutation(windows)[:chosen], windows)
            samples.append((state.copy(), cls.copy(), *order))
        return samples

    def focused(size: tuple[int, int]) -> Any:
        """``keep`` の割合の窓だけを詳しく計算するモデル。"""
        import numpy as np

        from .pyramid_staged import build_focus_vit, split_pixels, window_order

        focus = build_focus_vit(
            vit(dynamic_img_size=True),
            size,
            out_blocks=FOCUS_BLOCKS,
            cell=cell,
            weigh_area=False,
        )
        windows = focus.late.windows
        order = window_order(range(math.ceil(windows * keep)), windows)
        image = np.zeros((size[0] * PATCH, size[1] * PATCH, 3), np.uint8)
        inputs = (*split_pixels(image, *order[:2], cell=cell), *order)
        return _convert(focus, tuple(torch.from_numpy(part) for part in inputs))

    def focus_samples(focus: Any, size: tuple[int, int]) -> list[Any]:
        import numpy as np

        from .pyramid_staged import split_pixels, window_order

        rng = np.random.default_rng(0)
        chosen, rest = focus.input(2).shape[0], focus.input(3).shape[0]
        samples = []
        for image in calibration_images:
            order = window_order(rng.permutation(chosen + rest)[:chosen], chosen + rest)
            pixels = split_pixels(
                fit_size(image, size), *order[:2], cell=cell
            )
            samples.append((*pixels, *order))
        return samples

    def scout_pair(size: tuple[int, int]) -> tuple[Any, Any]:
        from .pyramid_staged import build_scout_vit

        refined = None
        if scout_weights is not None:
            refined = vit(dynamic_img_size=True)
            refined.load_state_dict(torch.load(scout_weights, weights_only=True))
        early, late = build_scout_vit(
            vit(dynamic_img_size=True), size, split=split, out_blocks=FOCUS_BLOCKS[1:], refined=refined
        )
        cells = size[0] * size[1] // CELL**2
        tokens = torch.rand(size[0] * size[1] // 256, 256, early.model.norm.normalized_shape[0])
        order = torch.arange(cells).split([math.ceil(cells * scout_keep), cells - math.ceil(cells * scout_keep)])
        return _to_openvino(early, size), _convert(late, (tokens, tokens[:1, :1], *order))

    def refine_samples(early: Any, late: Any, images: list[Any]) -> list[Any]:
        import numpy as np

        compiled = ov.compile_model(early, "CPU")
        rng = np.random.default_rng(0)
        chosen, rest = late.input(2).shape[0], late.input(3).shape[0]
        samples = []
        for image in images:
            _, tokens, cls = compiled(image).values()
            order = rng.permutation(chosen + rest)
            parts = np.sort(order[:chosen]), np.sort(order[chosen:])
            samples.append((tokens.copy(), cls.copy(), *parts))
        return samples

    small_images = calibration(CALIBRATION_GRID)
    models: dict[str, Any] = {}
    if keep < 1 and scout:
        # 粗い窓を、元の大きさでは軽く、縮小画像では広さに応じて参照する。
        focus, focus_large = (focused(size) for size in (CALIBRATION_GRID, grid))
        pairs = {"focus": (focus, focus_large, focus_samples(focus, CALIBRATION_GRID))}
        sizes = scout_grid(CALIBRATION_GRID), scout_grid(grid)
        samples = calibration(sizes[0])
        if scout_keep < 1:
            (look, refine), (look_large, refine_large) = (scout_pair(size) for size in sizes)
            pairs["refine"] = (refine, refine_large, refine_samples(look, refine, samples))
        else:
            look, look_large = (
                _to_openvino(
                    build_pyramid_vit(vit(dynamic_img_size=True), size, out_blocks=FOCUS_BLOCKS),
                    size,
                )
                for size in sizes
            )
        pairs["scout"] = (look, look_large, samples)
    elif keep < 1:
        early, late = staged(CALIBRATION_GRID)
        early_large, late_large = staged(grid)
        pairs = {
            "early": (early, early_large, small_images),
            "late": (late, late_large, late_samples(early, late, small_images)),
        }
    else:
        fine, fine_large = (
            _to_openvino(build_pyramid_vit(vit(dynamic_img_size=True), size), size)
            for size in (CALIBRATION_GRID, grid)
        )
        pairs = {"fine": (fine, fine_large, small_images)}
    for name, (small, large, samples) in pairs.items():
        models[f"{name}_f32"] = large
        models[f"{name}_int8"] = transfer_quantization(small, _quantize(small, samples), large)
    whole = _to_openvino(GlobalViT().eval(), GLOBAL_GRID)
    models["global_f32"] = whole
    models["global_int8"] = _quantize(whole, calibration(GLOBAL_GRID))
    for name, model in models.items():
        size = scout_grid(grid) if name.startswith(("scout", "refine")) else grid
        model.set_rt_info(" ".join(map(str, size)), GRID_INFO)
        ov.save_model(model, str(output / f"{name}.xml"), compress_to_fp16=False)


def fit_size(image: Any, grid: tuple[int, int]) -> Any:
    """画像を、格子に合う大きさへ拡大・縮小する。"""
    import cv2

    size = (grid[1] * PATCH, grid[0] * PATCH)
    if (image.shape[1], image.shape[0]) == size:
        return image
    shrink = size[1] < image.shape[0]
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)


def preprocess(image: Any, grid: tuple[int, int]) -> Any:
    """BGR uint8 画像を、格子に合う大きさの正規化済み入力へ変換する。"""
    import cv2
    import numpy as np

    image = fit_size(image, grid)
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


def usual_distance(distance: Any, index: Any, bank_size: int) -> tuple[Any, Any]:
    """見本 1 点ごとに、良品のパッチが普段どれだけ離れているか（平均, 標準偏差）を求める。

    もともとばらつきの大きい見た目（印字や反射など）に近いパッチを、異常と間違えにくく
    するために使う。該当するパッチが少ない見本は、全体の値へ寄せる。

    Args:
        distance: 見本に使っていない良品の距離 ``(ブロック, パッチ)``。
        index: 最も近い見本の番号。形は ``distance`` と同じ。
    """
    import numpy as np

    means, stds = [], []
    for values, nearest in zip(distance.astype(np.float64), index, strict=True):
        count = np.bincount(nearest, minlength=bank_size) + PRIOR_PATCHES
        total = np.bincount(nearest, values, bank_size) + PRIOR_PATCHES * values.mean()
        mean = total / count
        squared = np.bincount(nearest, (values - mean[nearest]) ** 2, bank_size)
        means.append(mean)
        stds.append(np.sqrt((squared + PRIOR_PATCHES * values.var()) / count))
    return np.stack(means).astype(np.float32), np.stack(stds).astype(np.float32)


@dataclass
class PyramidDetector:
    """良品だけで登録し、画像ごとの異常マップとスコアを返す検知器。

    次の 3 つは登録後でも変えられる。変えるとスコアの大きさも変わるため、合否の
    しきい値は良品のスコアから決め直す。

    Attributes:
        detail: 詳しく見る窓の数を、モデルを作ったときの何倍にするか。大きいほど
            見落としにくく、遅くなる。``FocusDetector`` だけで有効。
        score_area: 画像スコアに使う、異常度が高い面積の割合。複数あれば、面積ごとの
            平均をさらに平均する。小さいほど小さな傷がスコアに出やすく、ごみなどにも
            反応しやすい。
        fine_weight: 元の大きさで見た異常度の重み（0〜1）。残りは縮小した
            画像の重みで、複数あれば等分する。
    """

    model_dir: Path
    precision: str = "int8"
    bank_size: int = 5000
    threads: int = 0
    detail: int = 1
    score_area: tuple[float, ...] = (0.003, 0.01)
    fine_weight: float = 0.5
    timings: dict[str, float] = field(default_factory=dict)
    model_names: ClassVar[tuple[str, ...]] = ("fine", "global")

    def __post_init__(self) -> None:
        import openvino as ov

        # サーバー用 CPU の行列命令（AMX）を使うと、int8 の特徴が元のモデルからずれる。
        # 最初のモデルを読み込む前に決めれば効く。利用者の指定があればそれに従う。
        os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_VNNI")
        self._core = ov.Core()
        self._config = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "f32",
        }
        if self.threads:
            self._config["INFERENCE_NUM_THREADS"] = self.threads
        self._models = {}
        for name in self.model_names:
            model = self._core.read_model(Path(self.model_dir) / f"{name}_{self.precision}.xml")
            self._models[name] = self._core.compile_model(model, "CPU", self._config)
            if name == self.model_names[0]:
                self.grids = {"fine": self._fine_grid(model), "global": GLOBAL_GRID}
        self._search: dict[str, Any] = {}
        self._stats: dict[str, Any] = {}

    def _fine_grid(self, model: Any) -> tuple[int, int]:
        shape = model.inputs[0].shape
        return shape[2] // PATCH, shape[3] // PATCH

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
        """最も近い見本との距離と、その見本の番号を返す小さな OpenVINO モデルを作る。"""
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
        best = op.topk(similarity, op.constant(np.int64(1)), 2, "max", "none", "i32")
        axis = op.constant(np.array([2]))
        distance = op.subtract(op.constant(np.float32(1.0)), op.squeeze(best.output(0), axis))
        model = ov.Model([distance, op.squeeze(best.output(1), axis)], [query])
        return self._core.compile_model(model, "CPU", self._config)

    def fit(self, images: Sequence[Callable[[], Any]], per_image: int = 1000) -> None:
        """良品画像から見本を作る。5枚に1枚は見本に使わず、普段の距離を測るために使う。

        Args:
            images: 呼ぶと BGR uint8 画像を返す関数の列（2枚以上）。
            per_image: 1画像・1ブロックから候補に取るパッチ数。
        """
        import numpy as np

        if len(images) < 2:
            raise ValueError("良品画像は2枚以上必要です")
        rng = np.random.default_rng(0)
        held_out = len(images[1::5])
        candidates: dict[str, list[Any]] = {}
        for number, load in enumerate(images):
            if number % 5 == 1:
                continue
            for name, value in self._training_features(load(), rng, len(images) - held_out).items():
                rows = rng.permutation(value.shape[1])[:per_image]
                candidates.setdefault(name, []).append(value[:, rows].copy())
        for name, parts in candidates.items():
            merged = np.concatenate(parts, axis=1)
            merged = merged[:, rng.permutation(merged.shape[1])[:MAX_CANDIDATES]]
            bank = np.stack([k_center(layer, self.bank_size) for layer in merged])
            self._search[name] = self._build_search(bank, self._query_patches(name))
        nearest: dict[str, list[Any]] = {name: [] for name in candidates}
        for load in images[1::5]:
            for name, value in self._training_features(load(), rng, held_out).items():
                size = self._query_patches(name)
                for start in range(0, value.shape[1], size):
                    found = self._search[name](value[:, start : start + size])
                    nearest[name].append((found[0].copy(), found[1].copy()))
        for name, parts in nearest.items():
            distance, index = (np.concatenate(part, axis=1) for part in zip(*parts, strict=True))
            self._stats[name] = usual_distance(distance, index, self.bank_size)

    def _query_patches(self, name: str) -> int:
        return self.grids[name][0] * self.grids[name][1]

    def _training_features(self, image: Any, rng: Any, images: int) -> dict[str, Any]:
        return self.features(image)

    def _score(self, name: str, features: Any) -> Any:
        """各パッチが普段の良品からどれだけ離れているかを、ブロック間で平均して返す。"""
        import numpy as np

        def run() -> Any:
            distance, index = self._search[name](features).values()
            mean, std = (np.take_along_axis(part, index, axis=1) for part in self._stats[name])
            return ((distance - mean) / std).mean(axis=0).astype(np.float32)

        return self._timed(f"search_{name}", run)

    def _distances(self, image: Any) -> dict[str, Any]:
        return {name: self._score(name, value) for name, value in self.features(image).items()}

    def predict(self, image: Any) -> tuple[float, Any]:
        """``(画像スコア, パッチ格子の異常マップ)`` を返す。"""
        if not self._search:
            raise RuntimeError("先に fit で良品を登録してください")
        distances = self._distances(image)

        def score() -> tuple[float, Any]:
            result = self._fuse(distances)
            return float(top_means(result, self.score_area).mean()), result

        return self._timed("fuse", score)

    def _fuse(self, distances: dict[str, Any]) -> Any:
        """縮尺ごとの異常マップを、元の大きさの格子にそろえて平均する。"""
        import cv2

        maps = {name: self._to_map(name, value) for name, value in distances.items()}
        fine = maps.pop("fine")
        size = self.grids["fine"][::-1]
        shrunk = [cv2.resize(part, size, interpolation=cv2.INTER_LINEAR) for part in maps.values()]
        weight = self.fine_weight
        return weight * fine + (1 - weight) * sum(shrunk) / len(shrunk)

    def _to_map(self, name: str, score: Any) -> Any:
        return score.reshape(self.grids[name])


@dataclass
class StagedDetector(PyramidDetector):
    """前段で良品から遠い窓を選び、その窓だけを最後まで計算する検知器。

    選ばなかった窓の異常度には、前段の特徴で求めた値を使う。
    """

    model_names: ClassVar[tuple[str, ...]] = ("early", "late", "global")

    def __post_init__(self) -> None:
        super().__post_init__()
        inputs = self._models["late"].inputs
        self.windows, self.own, self.dim = inputs[0].shape
        self.chosen = inputs[2].shape[0]

    def _query_patches(self, name: str) -> int:
        if name == "late":
            return self.chosen * self.own
        return super()._query_patches("fine" if name == "early" else name)

    def _early(self, image: Any) -> tuple[Any, Any, Any, Any]:
        inputs = self._timed(
            "preprocess",
            lambda: {name: preprocess(image, grid) for name, grid in self.grids.items()},
        )
        early = self._timed("early", lambda: self._models["early"](inputs["fine"]))
        features, state, cls = early.values()
        whole = self._timed("global", lambda: self._models["global"](inputs["global"])[0])
        return features.reshape(1, -1, self.dim), state, cls, whole

    def _late(self, state: Any, cls: Any, chosen: Any) -> tuple[Any, Any]:
        from .pyramid_staged import window_order

        order = window_order(chosen, self.windows)
        features = self._models["late"]([state, cls, *order])[0]
        return features.reshape(features.shape[0], -1, self.dim), order[0]

    def _training_features(self, image: Any, rng: Any, images: int) -> dict[str, Any]:
        """全窓を一度は選ぶように、後段を何度か計算する。"""
        import numpy as np

        early, state, cls, whole = self._early(image)
        late = [
            self._late(state, cls, chosen)[0].copy()
            for chosen in window_passes(self.windows, self.chosen, rng)
        ]
        return {"early": early, "late": np.concatenate(late, axis=1), "global": whole}

    def select(self, early_scores: Any) -> Any:
        """窓ごとに上位 5 パッチを平均し、大きい順に ``chosen`` 個の窓を選ぶ。"""
        import numpy as np

        top = np.partition(early_scores, -5, axis=1)[:, -5:].mean(axis=1)
        return np.argsort(-top)[: self.chosen]

    def _distances(self, image: Any) -> dict[str, Any]:
        early, state, cls, whole = self._early(image)
        result = self._score("early", early).reshape(self.windows, self.own)
        features, chosen = self._timed(
            "late", lambda: self._late(state, cls, self.select(result))
        )
        result[chosen] = self._score("late", features).reshape(self.chosen, self.own)
        return {"fine": result, "global": self._score("global", whole)}

    def _to_map(self, name: str, score: Any) -> Any:
        if name != "fine":
            return super()._to_map(name, score)
        rows, cols = self.grids["fine"]
        return from_windows(score, rows, cols)


@dataclass(frozen=True)
class Parts:
    """一部だけを細かく計算するモデルの、選ぶ数・総数・まとめる区画の一辺。"""

    chosen: int
    total: int
    cell: int


@dataclass
class FocusDetector(PyramidDetector):
    """縮小画像で良品と違う窓を選び、その窓だけを元の大きさで詳しく計算する検知器。

    計算しなかった窓の異常度には、縮小画像で求めた値を使う。縮小画像の異常マップは、
    元の大きさと全体画像の中間の縮尺として最後の平均にも加える。

    ``refine`` のモデルがあれば、縮小画像も、前半ブロックで怪しいとわかった区画だけを最後の
    ブロックまで細かく計算する。ほかの区画の異常度には、全体画像で求めた値を使う。
    """

    fine_weight: float = 1 / 3

    model_names: ClassVar[tuple[str, ...]] = ("focus", "scout", "global")

    def __post_init__(self) -> None:
        self.refines = (Path(self.model_dir) / f"refine_{self.precision}.xml").exists()
        if self.refines:
            self.model_names = (*self.model_names, "refine")
        super().__post_init__()
        self.own = 256
        _, coarse, chosen, rest = (part.shape[0] for part in self._models["focus"].inputs[:4])
        self.windows = Parts(chosen, chosen + rest, 16 // math.isqrt(coarse // rest))
        if self.refines:
            chosen, rest = (part.shape[0] for part in self._models["refine"].inputs[2:4])
            self.cells = Parts(chosen, chosen + rest, CELL)
        info = self._core.read_model(Path(self.model_dir) / f"scout_{self.precision}.xml")
        self.grids["scout"] = self._fine_grid(info)
        self._pool = ThreadPoolExecutor(self.threads or None)

    def _fine_grid(self, model: Any) -> tuple[int, int]:
        if not model.has_rt_info(GRID_INFO):
            raise ValueError("以前の形式のモデルです。export で作り直してください")
        rows, cols = (int(side) for side in model.get_rt_info(GRID_INFO).astype(str).split())
        return rows, cols

    def _query_patches(self, name: str) -> int:
        if name == "focus":
            return self.windows.chosen * self.own
        if name == "refine":
            return self.cells.chosen * CELL**2
        return super()._query_patches(name)

    def _inputs(self, image: Any) -> dict[str, Any]:
        """元の大きさの画像は、選んだ窓だけを変換するので uint8 のまま返す。"""

        def run() -> dict[str, Any]:
            return {
                name: fit_size(image, grid) if name == "fine" else preprocess(image, grid)
                for name, grid in self.grids.items()
            }

        return self._timed("preprocess", run)

    def _focus(self, image: Any, chosen: Any) -> tuple[Any, Any]:
        """``chosen`` の窓だけを元の大きさで計算し、特徴と窓番号を返す。"""
        from .pyramid_staged import split_pixels, window_order

        order = window_order(chosen, self.windows.total)
        pixels = split_pixels(image, *order[:2], self._pool, self.windows.cell)
        features = self._models["focus"]([*pixels, *order])[0]
        return features.reshape(features.shape[0], -1, features.shape[-1]), order[0]

    def _scout(self, image: Any) -> tuple[Any, Any, Any]:
        """縮小画像の特徴と、続きの計算に使うトークン・CLS を返す。"""
        found = list(self._models["scout"](image).values())
        if not self.refines:
            return found[0], None, None
        features, tokens, cls = found
        return features.reshape(1, -1, features.shape[-1]), tokens, cls

    def _refine(self, tokens: Any, cls: Any, chosen: Any) -> tuple[Any, Any]:
        """``chosen`` の区画だけを最後のブロックまで細かく計算し、特徴と区画番号を返す。"""
        from .pyramid_staged import window_order

        order = window_order(chosen, self.cells.total)[:2]
        return self._models["refine"]([tokens, cls, *order])[0], order[0]

    def _training_features(self, image: Any, rng: Any, images: int) -> dict[str, Any]:
        """窓や区画の組を変えて、詳しい計算を何度か行う。

        良品が ``images`` 枚あるとき、どこもその全体で平均 ``WINDOW_VIEWS`` 回以上
        選ばれる回数にする。枚数が少なければ、1 枚ごとに全体を計算する。
        """
        import numpy as np

        def cover(part: Parts, compute: Callable[[Any], tuple[Any, Any]]) -> Any:
            passes = window_passes(part.total, part.chosen, rng)
            passes = passes[: math.ceil(WINDOW_VIEWS * part.total / (images * part.chosen))]
            return np.concatenate([compute(chosen)[0].copy() for chosen in passes], axis=1)

        inputs = self._inputs(image)
        look, tokens, cls = self._scout(inputs["scout"])
        result = {
            "global": self._models["global"](inputs["global"])[0],
            "scout": look,
            "focus": cover(self.windows, lambda chosen: self._focus(inputs["fine"], chosen)),
        }
        if self.refines:
            result["refine"] = cover(self.cells, lambda chosen: self._refine(tokens, cls, chosen))
        return result

    def select(self, coarse_map: Any) -> list[Any]:
        """上位 20 パッチの平均が大きい順に、窓を ``detail`` 組選ぶ。"""
        import numpy as np

        part = self.windows
        top = np.partition(to_windows(coarse_map), -20, axis=1)[:, -20:].mean(axis=1)
        order = np.argsort(-top)
        passes = min(max(1, self.detail), math.ceil(part.total / part.chosen))
        return np.split(np.concatenate((order, order))[: passes * part.chosen], passes)

    def _look_closer(self, image: Any, coarse_map: Any) -> Any:
        """縮小画像の異常マップのうち、怪しい窓だけを元の大きさで計算し直す。"""
        import cv2

        rows, cols = self.grids["fine"]
        cell = self.windows.cell
        coarse = cv2.resize(coarse_map, (cols, rows), interpolation=cv2.INTER_LINEAR)
        result = to_windows(coarse, cell=cell)
        spent = {"focus": 0.0, "search_focus": 0.0}
        for group in self.select(coarse):
            features, chosen = self._timed("focus", lambda group=group: self._focus(image, group))
            result[chosen] = self._score("focus", features).reshape(self.windows.chosen, self.own)
            for key in spent:
                spent[key] += self.timings[key]
        self.timings.update(spent)
        return from_windows(result, rows, cols, cell=cell)

    def _scout_map(self, image: Any, whole: Any) -> Any:
        """縮小画像の異常マップを返す。``whole`` は全体画像の異常マップ。"""
        import cv2
        import numpy as np

        rows, cols = self.grids["scout"]
        features, tokens, cls = self._timed("scout", lambda: self._scout(image))
        early = self._score("scout", features)
        if not self.refines:
            return early.reshape(rows, cols)
        early = early.reshape(self.cells.total, -1)
        result = to_windows(cv2.resize(whole, (cols, rows), interpolation=cv2.INTER_LINEAR))
        result = result.reshape(early.shape)
        # 前半ブロックと全体画像の異常度を足し、上位 4 パッチの平均が大きい区画を選ぶ。
        top = np.partition(early + result, -4, axis=1)[:, -4:].mean(axis=1)
        chosen = np.argsort(-top)[: self.cells.chosen]
        late, chosen = self._timed("refine", lambda: self._refine(tokens, cls, chosen))
        blocks = late.shape[0]
        score = self._score("refine", late).reshape(self.cells.chosen, -1)
        result[chosen] = (early[chosen] + blocks * score) / (1 + blocks)
        return from_windows(result, rows, cols)

    def _distances(self, image: Any) -> dict[str, Any]:
        inputs = self._inputs(image)
        whole = self._timed("global", lambda: self._models["global"](inputs["global"])[0])
        whole = self._score("global", whole).reshape(self.grids["global"])
        look = self._scout_map(inputs["scout"], whole)
        return {"fine": self._look_closer(inputs["fine"], look), "scout": look, "global": whole}


def top_means(anomaly_map: Any, areas: Sequence[float]) -> Any:
    """異常度の高い順に ``areas`` の割合だけ取り、それぞれの平均を返す。"""
    import numpy as np

    values = anomaly_map.reshape(-1)
    counts = [max(1, int(values.size * area)) for area in areas]
    top = np.sort(np.partition(values, -max(counts))[-max(counts) :])
    return np.array([top[-count:].mean() for count in counts])


def window_passes(windows: int, chosen: int, rng: Any) -> list[Any]:
    """全窓をどれかの回で必ず選ぶように、``chosen`` 個ずつの組へ分ける。"""
    import numpy as np

    order = rng.permutation(windows)
    passes = math.ceil(windows / chosen)
    padded = np.concatenate((order, order))[: passes * chosen]
    return np.split(padded, passes)


def to_windows(grid: Any, window: int = 16, cell: int = 4) -> Any:
    """格子 ``(縦, 横)`` を、窓の順に並んだ ``(窓, 窓内パッチ)`` へ並べ替える。"""
    rows, cols = grid.shape
    side = window // cell
    parts = grid.reshape(rows // window, side, cell, cols // window, side, cell)
    return parts.transpose(0, 3, 1, 4, 2, 5).reshape(-1, window * window).copy()


def from_windows(values: Any, rows: int, cols: int, window: int = 16, cell: int = 4) -> Any:
    """窓の順に並んだ ``(窓, 窓内パッチ)`` を、格子 ``(rows, cols)`` へ戻す。"""
    side = window // cell
    parts = values.reshape(rows // window, cols // window, side, side, cell, cell)
    return parts.transpose(0, 2, 4, 1, 3, 5).reshape(rows, cols)


def load_detector(model_dir: Path, *args: Any, **kwargs: Any) -> PyramidDetector:
    """フォルダにあるモデルに合わせて検知器を作る。"""
    folder = Path(model_dir)
    kind = PyramidDetector
    for candidate, name in ((StagedDetector, "late"), (FocusDetector, "focus")):
        if (folder / f"{name}_f32.xml").exists():
            kind = candidate
    return kind(folder, *args, **kwargs)
