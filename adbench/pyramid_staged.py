"""怪しい窓だけを最後のブロックまで計算する、2 段構えの 3 段階 Attention ViT。

前段（全窓、``split`` ブロック）の特徴を良品と比べ、良品から遠い窓を ``keep`` 個だけ
選ぶ。後段では、選んだ窓は全パッチを、残りの窓は ``cell`` 四方の平均だけを計算する。
残りの窓も粗い文脈として参照されるため、選んだ窓は画像全体を見続けられる。

選ぶ個数は固定なので、処理時間は画像の内容によらずほぼ一定になる。
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from .pyramid_vit import build_pyramid_vit, neighbour_tables


class EarlyStage(nn.Module):
    """画像から ``(正規化済み特徴, トークン, CLS)`` を窓の順で返す。"""

    def __init__(self, model: Any, split: int) -> None:
        super().__init__()
        self.model = model
        self.split = split

    def forward(self, image: Any) -> Any:
        model = self.model
        x = model.to_windows(model.patch(image)) + model.position
        cls = model.cls
        for block in model.blocks[: self.split]:
            x, cls = block(x, cls, model.index, model.bias, model.cls_bias)
        return F.normalize(model.norm(x), dim=-1), x, cls


class LateStage(nn.Module):
    """選んだ窓の特徴 ``(出力ブロック, keep, 窓内パッチ, 次元)`` を返す。"""

    def __init__(
        self,
        model: Any,
        split: int,
        grid: tuple[int, int],
        window: int,
        cell: int,
        out_blocks: tuple[int, ...],
        heads: int,
    ) -> None:
        super().__init__()
        self.blocks = model.blocks[split:]
        self.norm = model.norm
        self.outputs = tuple(number - split for number in out_blocks)
        rows, cols = grid[0] // window, grid[1] // window
        self.windows, self.own = rows * cols, window * window
        self.group = cell * cell
        self.cells = self.own // self.group
        self.heads = heads
        index, bias = neighbour_tables(rows, cols, window, cell)
        own_cells = torch.full((self.windows, self.cells), 2 * math.log(cell))
        self.register_buffer("index", index)
        self.register_buffer("fine_bias", bias)
        self.register_buffer("coarse_bias", torch.cat((own_cells, bias[:, self.own :]), 1))
        self.register_buffer("cls_bias", model.cls_bias.clone())

    def _split_heads(self, x: Any) -> Any:
        shape = (x.shape[0], x.shape[1], self.heads, x.shape[2] // self.heads)
        return x.reshape(shape).transpose(1, 2)

    def _step(
        self, block: Any, fine: Any, coarse: Any, cls: Any, chosen: Any, rest: Any, inverse: Any
    ) -> Any:
        dim = fine.shape[-1]
        fine_in, coarse_in, cls_in = block.norm1(fine), block.norm1(coarse), block.norm1(cls)
        pooled = fine_in.reshape(len(fine), self.cells, self.group, dim).mean(2)
        near = torch.cat((pooled, coarse_in)).index_select(0, inverse)
        far = torch.cat((cls_in, near.mean(1)[None]), dim=1)
        near_kv = [project(near) for project in (block.key, block.value)]
        far_kv = [self._split_heads(project(far)) for project in (block.key, block.value)]

        def attend(query: Any, own: list[Any], which: Any, table: Any) -> Any:
            count, ring_size = query.shape[0], self.index.shape[1]
            ring = self.index.index_select(0, which).reshape(-1)
            key, value = (
                torch.cat(
                    (
                        self._split_heads(part),
                        self._split_heads(
                            grid.reshape(-1, dim).index_select(0, ring).reshape(count, ring_size, dim)
                        ),
                        distant.expand(count, -1, -1, -1),
                    ),
                    dim=2,
                )
                for part, grid, distant in zip(own, near_kv, far_kv, strict=True)
            )
            bias = table.index_select(0, which)[:, None, None, :]
            logits = self._split_heads(block.query(query)) @ key.transpose(-1, -2) + bias
            out = (logits.softmax(-1) @ value).transpose(1, 2)
            return block.proj(out.reshape(count, query.shape[1], dim))

        fine_own = [block.key(fine_in), block.value(fine_in)]
        coarse_own = [grid.index_select(0, rest) for grid in near_kv]
        fine = fine + block.ls1(attend(fine_in, fine_own, chosen, self.fine_bias))
        coarse = coarse + block.ls1(attend(coarse_in, coarse_own, rest, self.coarse_bias))
        cls_logits = self._split_heads(block.query(cls_in)) @ far_kv[0].transpose(-1, -2)
        cls_out = (cls_logits + self.cls_bias).softmax(-1) @ far_kv[1]
        cls = cls + block.ls1(block.proj(cls_out.transpose(1, 2).reshape(1, 1, dim)))
        return tuple(x + block.ls2(block.mlp(block.norm2(x))) for x in (fine, coarse, cls))

    def forward(self, x: Any, cls: Any, chosen: Any, rest: Any, inverse: Any) -> Any:
        dim = x.shape[-1]
        fine = x.index_select(0, chosen)
        coarse = x.index_select(0, rest)
        coarse = coarse.reshape(coarse.shape[0], self.cells, self.group, dim).mean(2)
        outputs = []
        for number, block in enumerate(self.blocks):
            fine, coarse, cls = self._step(block, fine, coarse, cls, chosen, rest, inverse)
            if number in self.outputs:
                outputs.append(F.normalize(self.norm(fine), dim=-1))
        return torch.stack(outputs)


class ScoutStage(nn.Module):
    """縮小画像を ``split`` ブロックだけ計算し、窓を選ぶための特徴を返す。"""

    def __init__(self, early: EarlyStage) -> None:
        super().__init__()
        self.early = early

    def forward(self, image: Any) -> Any:
        return self.early(image)[0]


class FocusStage(nn.Module):
    """画像から、選んだ窓だけを最初のブロックから詳細に計算する。"""

    def __init__(self, model: Any, late: LateStage) -> None:
        super().__init__()
        self.model = model
        self.late = late

    def forward(self, image: Any, chosen: Any, rest: Any, inverse: Any) -> Any:
        x = self.model.to_windows(self.model.patch(image)) + self.model.position
        return self.late(x, self.model.cls, chosen, rest, inverse)


def scout_grid(grid: tuple[int, int], ratio: float = 2.5, window: int = 16) -> tuple[int, int]:
    """窓を選ぶための縮小画像の格子。

    縮小しすぎると微小な欠陥のある窓を選べなくなるため、画像の大きさによらず
    縮小率をおよそ ``ratio`` に保つ。
    """
    rows, cols = (max(2, round(side / ratio / window)) * window for side in grid)
    return rows, cols


def build_focus_vit(
    vit: Any,
    grid: tuple[int, int],
    *,
    window: int = 16,
    cell: int = 4,
    out_blocks: tuple[int, ...] = (9, 11),
) -> FocusStage:
    """全ブロックで、選んだ窓は詳細に、残りの窓は粗く計算するモデルを作る。"""
    model = build_pyramid_vit(vit, grid, window=window, cell=cell, out_blocks=out_blocks)
    heads = vit.blocks[0].attn.num_heads
    late = LateStage(model, 0, grid, window, cell, out_blocks, heads)
    return FocusStage(model, late).eval()


def build_staged_vit(
    vit: Any,
    grid: tuple[int, int],
    *,
    split: int = 4,
    window: int = 16,
    cell: int = 4,
    out_blocks: tuple[int, ...] = (9, 11),
) -> tuple[EarlyStage, LateStage]:
    """timm の DINOv2 を前段と後段に分けて返す。"""
    if not 0 < split <= min(out_blocks):
        raise ValueError("split は 1 以上、かつ最初の出力ブロックより前にしてください")
    model = build_pyramid_vit(vit, grid, window=window, cell=cell, out_blocks=out_blocks)
    heads = vit.blocks[0].attn.num_heads
    late = LateStage(model, split, grid, window, cell, out_blocks, heads)
    return EarlyStage(model, split).eval(), late.eval()


def window_order(chosen: Any, windows: int) -> tuple[Any, Any, Any]:
    """選んだ窓番号から、後段の入力 ``(chosen, rest, inverse)`` を作る。"""
    import numpy as np

    chosen = np.sort(np.asarray(chosen, dtype=np.int64))
    rest = np.setdiff1d(np.arange(windows, dtype=np.int64), chosen)
    return chosen, rest, np.argsort(np.concatenate((chosen, rest))).astype(np.int64)
