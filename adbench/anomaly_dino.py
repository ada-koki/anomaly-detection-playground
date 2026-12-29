"""AnomalyDINO（DINOv2 / DINOv3 のパッチ特徴 + 最近傍探索）の生成。

Anomalib 2.7 の ``AnomalyDINO`` をそのまま使うと、推論時に
「テストパッチ数 × メモリバンク行数」の行列を同時に3つ確保する。学習画像を全数
使う条件（full-shot）では 448px で約 5 GB、672px では約 25 GB になり、16 GB の
ホストでは動かない。ここでは最近傍探索だけをメモリバンク方向に分割し、
結果（コサイン距離の最小 k 件）を変えずにメモリを抑える。

torch / anomalib は関数内で遅延 import する。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .hierarchical_attention import HierarchicalConfig, apply_hierarchical_attention

DEFAULT_ENCODER = "vit_small_patch14_dinov2"
# メモリバンクを1回に比較する行数。1024 パッチなら約 256 MiB の行列になる。
DEFAULT_BANK_CHUNK_ROWS = 65536


def nearest_cosine_distances(
    features: Any,
    memory_bank: Any,
    k: int,
    chunk_rows: int = DEFAULT_BANK_CHUNK_ROWS,
) -> Any:
    """L2 正規化済み特徴同士の、近傍 k 件の平均コサイン距離を返す。

    Args:
        features: 形状 ``(Q, D)``。
        memory_bank: 形状 ``(M, D)``。
        k: 近傍数。
        chunk_rows: メモリバンクを分割する行数。

    Returns:
        形状 ``(Q,)`` の距離。
    """
    import torch

    if k < 1 or chunk_rows < 1:
        raise ValueError("k と chunk_rows には1以上を指定してください")
    best = None
    for start in range(0, memory_bank.shape[0], chunk_rows):
        chunk = memory_bank[start : start + chunk_rows]
        similarity = features @ chunk.T
        if k == 1:
            # topk より amax の方が速い。
            top = similarity.amax(dim=1, keepdim=True)
        else:
            top = similarity.topk(min(k, chunk.shape[0]), dim=1).values
        if best is not None:
            top = torch.cat((best, top), dim=1)
            top = top.topk(min(k, top.shape[1]), dim=1).values
        best = top
    if best is None:
        raise RuntimeError("メモリバンクが空です。先に学習（fit）してください")
    return (1.0 - best).clamp(min=0.0, max=2.0).mean(dim=1)


def tiled_patch_features(
    extract: Callable[[Any], Any], images: Any, patch: int, tile_patches: int
) -> Any:
    """画像を重なりなしのタイルに分けて特徴を抽出し、元の格子順に並べ直す。

    タイルは最大 ``tile_patches`` 四方のパッチで、端は小さくなる。タイルをまたぐ
    文脈は参照されない。位置埋め込みはタイルごとに補間される。
    """
    import torch

    batch, _, height, width = images.shape
    side = patch * tile_patches
    rows = []
    for top in range(0, height, side):
        columns = []
        for left in range(0, width, side):
            tile = images[:, :, top : top + side, left : left + side]
            grid_h, grid_w = tile.shape[2] // patch, tile.shape[3] // patch
            columns.append(extract(tile).reshape(batch, grid_h, grid_w, -1))
        rows.append(torch.cat(columns, dim=2))
    return torch.cat(rows, dim=1).flatten(1, 2)


def nearest_cosine_distances_bf16(
    features: Any,
    memory_bank: Any,
    memory_bank_bf16: Any,
    chunk_rows: int = 4096,
    query_rows: int = 1024,
) -> Any:
    """bf16 で候補を絞り、候補だけ float32 で計算し直した最近傍コサイン距離を返す。

    AMX / AVX512-BF16 を持つ CPU で速い。``chunk_rows`` 行ごとの最良候補を
    1つずつ残して再計算するため、bf16 の丸めで候補を取り違えない限り厳密値になる。
    """
    import torch

    results = []
    for start in range(0, features.shape[0], query_rows):
        query = features[start : start + query_rows]
        query_bf16 = query.bfloat16()
        candidates = []
        for offset in range(0, memory_bank.shape[0], chunk_rows):
            similarity = query_bf16 @ memory_bank_bf16[offset : offset + chunk_rows].T
            candidates.append(similarity.argmax(dim=1, keepdim=True) + offset)
        rows = torch.cat(candidates, dim=1)
        exact = torch.einsum("qd,qkd->qk", query, memory_bank[rows])
        results.append(exact.amax(dim=1))
    return (1.0 - torch.cat(results)).clamp(min=0.0, max=2.0)


def make_anomaly_dino(
    *,
    image_size: int,
    keep_aspect: bool = False,
    encoder_name: str = DEFAULT_ENCODER,
    num_neighbours: int = 1,
    masking: bool = False,
    bank_chunk_rows: int = DEFAULT_BANK_CHUNK_ROWS,
    bf16: bool = False,
    bank_ratio: float = 1.0,
    attention: HierarchicalConfig | None = None,
    tile_patches: int | None = None,
) -> Any:
    """最近傍探索を分割した ``AnomalyDINO`` を返す。

    Args:
        image_size: 入力サイズ。
        keep_aspect: True なら縦横比を保ち短辺を ``image_size`` にする（論文の条件）。
            False なら正方形へ変形する。
        encoder_name: timm の DINO 系モデル名。
        num_neighbours: 近傍数。
        masking: PCA による背景除去を使うか。
        bank_chunk_rows: 1回に比較するメモリバンク行数。
        bf16: 特徴抽出と近傍候補の絞り込みを bfloat16 で行う。
        bank_ratio: メモリバンクを無作為に間引いて残す割合（1.0 で間引かない）。
        attention: 階層 Attention の設定。None なら元の Attention。
        tile_patches: 指定すると、この枚数四方のパッチごとに分割して特徴を抽出する。
    """
    if not 0 < bank_ratio <= 1:
        raise ValueError("bank_ratio には0より大きく1以下の値を指定してください")
    if bf16 and num_neighbours != 1:
        raise ValueError("bf16 は num_neighbours=1 のみ対応です")

    import torch
    from anomalib.data import InferenceBatch
    from anomalib.models import AnomalyDINO
    from anomalib.models.image.anomaly_dino.torch_model import AnomalyDINOModel
    from torch.nn import functional as F  # noqa: N812

    class ChunkedAnomalyDINOModel(AnomalyDINOModel):
        """距離計算の分割と、任意の高速化を加えた torch model。"""

        def extract_features(self, image_tensor: Any) -> Any:
            with torch.autocast(image_tensor.device.type, torch.bfloat16, enabled=bf16):
                extract = super().extract_features
                if tile_patches is None:
                    features = extract(image_tensor)
                else:
                    features = tiled_patch_features(
                        extract, image_tensor, self.patch_size, tile_patches
                    )
            return features.float()

        def fit(self) -> None:
            super().fit()
            if bank_ratio < 1:
                rows = self.memory_bank.shape[0]
                keep = max(1, round(rows * bank_ratio))
                generator = torch.Generator().manual_seed(0)
                chosen = torch.randperm(rows, generator=generator)[:keep].sort().values
                self.memory_bank = self.memory_bank[chosen.to(self.memory_bank.device)]

        def _distances(self, selected: Any) -> Any:
            if not bf16:
                return nearest_cosine_distances(
                    selected,
                    self.memory_bank,
                    max(1, self.num_neighbours),
                    bank_chunk_rows,
                )
            cached = getattr(self, "_bank_bf16", None)
            if cached is None or cached[0] is not self.memory_bank:
                cached = (self.memory_bank, self.memory_bank.bfloat16())
                self._bank_bf16 = cached
            return nearest_cosine_distances_bf16(selected, *cached)

        def forward(self, input_tensor: Any) -> Any:
            if self.training:
                return super().forward(input_tensor)

            batch, _, height, width = input_tensor.shape
            patch = self.patch_size
            crop_h, crop_w = height % patch, width % patch
            top, left = crop_h // 2, crop_w // 2
            bottom, right = crop_h - top, crop_w - left
            inner = (height - crop_h, width - crop_w)
            grid = (inner[0] // patch, inner[1] // patch)

            images = input_tensor.type(self.memory_bank.dtype)
            images = images[:, :, top : top + inner[0], left : left + inner[1]]
            features = self.extract_features(images)
            if self.masking:
                masks = torch.from_numpy(
                    self.compute_background_masks(features.detach().cpu().numpy(), grid)
                ).to(features.device)
            else:
                masks = torch.ones(
                    features.shape[:2], dtype=torch.bool, device=features.device
                )

            selected = F.normalize(features[masks], p=2, dim=1).to(self.memory_bank.dtype)
            distances = torch.zeros(
                masks.shape, device=features.device, dtype=self.memory_bank.dtype
            )
            distances[masks] = self._distances(selected)

            score = self.mean_top1p(distances)
            anomaly_map = self.anomaly_map_generator(
                distances.view(batch, 1, *grid), inner
            )
            if crop_h or crop_w:
                anomaly_map = F.pad(
                    anomaly_map, (left, right, top, bottom), mode="replicate"
                )
            return InferenceBatch(pred_score=score, anomaly_map=anomaly_map)

    size = image_size if keep_aspect else (image_size, image_size)
    model = AnomalyDINO(
        encoder_name=encoder_name,
        num_neighbours=num_neighbours,
        masking=masking,
        pre_processor=AnomalyDINO.configure_pre_processor(image_size=size),
        visualizer=False,
    )
    # 重みを二重に読み込まないよう、生成済みモデルのクラスだけを差し替える。
    model.model.__class__ = ChunkedAnomalyDINOModel
    if attention is not None:
        apply_hierarchical_attention(
            model.model.feature_encoder.feature_extractor, attention
        )
    return model
