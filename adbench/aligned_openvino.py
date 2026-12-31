"""位置をそろえた製品のための検知器。良品の同じ場所とだけ比べる。

``pyramid_openvino`` は良品のどことでも比べるので、欠けた所が別の場所の無地と似ていると
見逃しやすい。撮った画像の位置と向きが数画素以内にそろい、良品どうしで模様の位置が
変わらない製品なら、同じ場所とだけ比べるほうが見逃しが少ない。

1. 画像を拡大して 448px のマスに切り、DINOv2 の浅いブロックの特徴を計算する。
2. パッチごとに、良品すべての同じ場所と、そのとなりのパッチとの距離の最小値を求める。
3. 場所ごとの上限を引く。上限は、良品 1 枚ずつを残りの良品と比べたときの最大の距離。
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .pyramid_openvino import PATCH, _convert, _quantize, preprocess

TILE = 32
BLOCK = 4
STREAMS = 2
MODEL_NAME = "tile"


def export_tile_model(
    output: Path,
    calibration_images: Sequence[Any],
    *,
    encoder: str = "vit_small_patch14_dinov2",
    block: int = 3,
    vit: Any = None,
) -> None:
    """448px のマス 1 つから、``block`` 番目（0 始まり）の特徴を返すモデルを保存する。"""
    import openvino as ov
    import timm
    from torch import nn
    from torch.nn import functional as F

    side = TILE * PATCH
    source = vit or timm.create_model(encoder, pretrained=True, img_size=side).eval()

    class TileViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vit = source

        def forward(self, image: Any) -> Any:
            (features,) = self.vit.forward_intermediates(
                image,
                indices=[block],
                norm=True,
                output_fmt="NLC",
                intermediates_only=True,
                stop_early=True,
            )
            return F.normalize(features, dim=-1)

    samples = [preprocess(image, (TILE, TILE)) for image in calibration_images]
    import torch

    model = _convert(TileViT().eval(), (torch.rand(1, 3, side, side),))
    output.mkdir(parents=True, exist_ok=True)
    for name, item in (("f32", model), ("int8", _quantize(model, samples))):
        ov.save_model(item, str(output / f"{MODEL_NAME}_{name}.xml"), compress_to_fp16=False)


def to_blocks(features: Any) -> Any:
    """``(縦, 横, 次元)`` を ``(ブロック, BLOCK², 次元)`` へ並べ替える。"""
    rows, cols, dim = features.shape
    parts = features.reshape(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK, dim)
    return parts.transpose(0, 2, 1, 3, 4).reshape(-1, BLOCK * BLOCK, dim)


def from_blocks(values: Any, rows: int, cols: int) -> Any:
    """``(ブロック, BLOCK²)`` を ``(rows, cols)`` へ戻す。"""
    parts = values.reshape(rows // BLOCK, cols // BLOCK, BLOCK, BLOCK)
    return parts.transpose(0, 2, 1, 3).reshape(rows, cols)


def surroundings(features: Any, reach: int) -> Any:
    """ブロックごとに、周りへ ``reach`` 広げた範囲の特徴 ``(ブロック, (BLOCK+2reach)², 次元)``。"""
    import numpy as np

    dim, side = features.shape[-1], BLOCK + 2 * reach
    padded = np.pad(features, ((reach, reach), (reach, reach), (0, 0)))
    view = np.lib.stride_tricks.sliding_window_view(padded, (side, side), axis=(0, 1))
    view = view[::BLOCK, ::BLOCK].transpose(0, 1, 3, 4, 2)
    return view.reshape(-1, side * side, dim)


def allowed_pairs(reach: int) -> Any:
    """ブロック内のパッチが、周りのどのパッチと比べてよいか ``(BLOCK², (BLOCK+2reach)²)``。"""
    import numpy as np

    own = np.stack(np.divmod(np.arange(BLOCK**2), BLOCK), 1)[:, None] + reach
    side = BLOCK + 2 * reach
    other = np.stack(np.divmod(np.arange(side**2), side), 1)[None]
    return np.abs(own - other).max(-1) <= reach


@dataclass
class AlignedDetector:
    """位置のそろった良品だけで登録し、画像スコアと異常マップを返す検知器。

    スコアは場所ごとの上限をどれだけ超えたかで、0 付近が良品の範囲の端になる。

    ``score_pixels``・``mask`` は登録後でも変えられる。``zoom``・``reach`` を変えたら
    登録し直す。

    Attributes:
        precision: ``int8``・``f32``・``bf16``。``bf16`` は対応する CPU（AMX など）だけで速い。
        zoom: 画像を何倍に拡大して見るか。448px のマスで割り切れる、いちばん近い
            大きさにする。大きいほど小さな欠けを見つけやすく、遅くなる。
        reach: 同じ場所から何パッチ離れた所まで比べるか。1 パッチは元の画像の
            ``14 / zoom`` 画素に当たる。
        score_pixels: 画像スコアに使う、異常度が高い所の面積（元の画像の画素数）。
            複数あれば、面積ごとの平均をさらに平均する。小さいほど小さな欠けがスコアに
            出やすく、ごみにも反応しやすい。
        mask: 検査する所が 0 以外の画像（元の画像と同じ大きさ）。背景や、光り方が 1 個
            ごとに違う縁を外すために使う。None なら全体を検査する。
    """

    model_dir: Path
    precision: str = "int8"
    zoom: float = 1.3
    reach: int = 1
    score_pixels: tuple[int, ...] = (2000, 6000)
    mask: Any = None
    threads: int = 0
    timings: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        import openvino as ov

        # pyramid_openvino と同じ理由で、int8 では AMX を使わない。
        if self.precision == "int8":
            os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_VNNI")
        self._ov = ov
        self._core = ov.Core()
        self._config = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "bf16" if self.precision == "bf16" else "f32",
        }
        if self.threads:
            self._config["INFERENCE_NUM_THREADS"] = self.threads
        weights = "int8" if self.precision == "int8" else "f32"
        path = Path(self.model_dir) / f"{MODEL_NAME}_{weights}.xml"
        model = self._core.read_model(path)
        # マスを 2 つずつ並べて計算すると、1 つずつより速い。
        parallel = {"PERFORMANCE_HINT": "THROUGHPUT", "NUM_STREAMS": STREAMS}
        compiled = self._core.compile_model(model, "CPU", self._config | parallel)
        self._dim = compiled.output(0).shape[-1]
        self._tiles = ov.AsyncInferQueue(compiled, STREAMS)
        self._search: Any = None

    def _grid_for(self, image: Any) -> tuple[int, int]:
        rows, cols = (
            max(1, round(side * self.zoom / (TILE * PATCH))) * TILE for side in image.shape[:2]
        )
        return rows, cols

    def features(self, image: Any) -> Any:
        """``(縦, 横, 次元)`` の特徴を返す。"""
        import numpy as np

        start = time.perf_counter()
        rows, cols = self.grid
        pixels = preprocess(image, self.grid)
        self.timings["preprocess"] = time.perf_counter() - start
        start = time.perf_counter()
        result = np.empty((rows, cols, self._dim), np.float32)

        def store(request: Any, place: tuple[slice, slice]) -> None:
            result[place] = request.get_output_tensor(0).data.reshape(TILE, TILE, -1)

        self._tiles.set_callback(store)
        side = TILE * PATCH
        for row in range(0, rows, TILE):
            for col in range(0, cols, TILE):
                top, left = row * PATCH, col * PATCH
                tile = np.ascontiguousarray(pixels[:, :, top : top + side, left : left + side])
                self._tiles.start_async(tile, (slice(row, row + TILE), slice(col, col + TILE)))
        self._tiles.wait_all()
        self.timings["features"] = time.perf_counter() - start
        return result

    def _build_search(self, goods: Any) -> Any:
        """良品 1 枚ごとの、最も近いパッチとの類似度を返す小さなモデルを作る。"""
        import numpy as np
        from openvino import opset13 as op

        count, rows, cols, dim = goods.shape
        size = (BLOCK + 2 * self.reach) ** 2
        blocks = rows * cols // BLOCK**2
        bank = np.empty((blocks, size * count, dim), np.float16)
        for number, item in enumerate(goods):
            bank[:, number * size : (number + 1) * size] = surroundings(item, self.reach)
        query = op.parameter([blocks, BLOCK**2, dim], np.float32)
        right = op.convert(op.constant(bank), np.float32)
        similarity = op.matmul(query, right, False, True)
        shape = op.constant(np.array([blocks, BLOCK**2, count, size]))
        penalty = np.where(allowed_pairs(self.reach), 0.0, -10.0).astype(np.float32)
        masked = op.add(
            op.reshape(similarity, shape, False), op.constant(penalty[None, :, None])
        )
        best = op.reduce_max(masked, op.constant(np.array([3])), False)
        return self._core.compile_model(self._ov.Model([best], [query]), "CPU", self._config)

    def fit(self, images: Sequence[Callable[[], Any]]) -> None:
        """良品を登録し、場所ごとの上限を求める。

        同じ 1 個を撮った画像が何枚もあると、上限を低く見積もる。なるべく別の個体を使う。

        Args:
            images: 呼ぶと BGR uint8 画像を返す関数の列（3 枚以上、大きさは同じ）。
        """
        import cv2
        import numpy as np

        if len(images) < 3:
            raise ValueError("良品画像は3枚以上必要です")
        first = images[0]()
        self.size = first.shape[:2]
        self.grid = self._grid_for(first)
        goods = np.stack([self.features(self._checked(load())).astype(np.float16) for load in images])
        self._search = self._build_search(goods)
        limit = np.full(self.grid, -np.inf, np.float32)
        for number, item in enumerate(goods):
            similarity = self._similarity(item.astype(np.float32))
            others = np.delete(similarity, number, axis=2).max(axis=2)
            np.maximum(limit, from_blocks(1 - others, *self.grid), out=limit)
        # 位置のわずかなずれで隣のパッチが離れることもあるので、上限を 1 パッチ広げる。
        self.limit = cv2.dilate(limit, np.ones((3, 3), np.uint8))

    def _checked(self, image: Any) -> Any:
        if image.shape[:2] != self.size:
            raise ValueError(f"画像の大きさが登録時 {self.size} と違います: {image.shape[:2]}")
        return image

    def _similarity(self, features: Any) -> Any:
        return self._search(to_blocks(features))[0]

    def predict(self, image: Any) -> tuple[float, Any]:
        """``(画像スコア, パッチ格子の異常マップ)`` を返す。"""
        if self._search is None:
            raise RuntimeError("先に fit で良品を登録してください")
        features = self.features(self._checked(image))
        start = time.perf_counter()
        similarity = self._similarity(features).max(axis=2)
        result = from_blocks(1 - similarity, *self.grid) - self.limit
        self.timings["search"] = time.perf_counter() - start
        return self.score(result), result

    def score(self, anomaly_map: Any) -> float:
        """検査する範囲のうち、異常度の高い ``score_pixels`` 画素分の平均を返す。"""
        import cv2
        import numpy as np

        values = anomaly_map
        if self.mask is not None:
            inside = (np.asarray(self.mask) > 0).astype(np.float32)
            inside = cv2.resize(inside, self.grid[::-1], interpolation=cv2.INTER_AREA) >= 0.5
            values = anomaly_map[inside]
        values = np.sort(values, axis=None)[::-1]
        per_patch = self.size[0] * self.size[1] / (self.grid[0] * self.grid[1])
        counts = [max(1, round(area / per_patch)) for area in self.score_pixels]
        return float(np.mean([values[:count].mean() for count in counts]))
