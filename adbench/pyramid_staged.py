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

PATCH = 14
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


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
        weigh_area: bool = True,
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
        if not weigh_area:
            bias, own_cells = bias.clamp(max=0), torch.zeros_like(own_cells)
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
        coarse = x.index_select(0, rest)
        coarse = coarse.reshape(coarse.shape[0], self.cells, self.group, x.shape[-1]).mean(2)
        return self.run(x.index_select(0, chosen), coarse, cls, chosen, rest, inverse)

    def run(self, fine: Any, coarse: Any, cls: Any, chosen: Any, rest: Any, inverse: Any) -> Any:
        """選んだ窓の全パッチ ``fine`` と、残りの窓の区画平均 ``coarse`` から計算する。"""
        outputs = []
        for number, block in enumerate(self.blocks):
            fine, coarse, cls = self._step(block, fine, coarse, cls, chosen, rest, inverse)
            if number in self.outputs:
                outputs.append(F.normalize(self.norm(fine), dim=-1))
        return torch.stack(outputs)


class MixedStage(nn.Module):
    """選んだ区画は全パッチを、残りの区画は平均 1 個だけを、通常の Attention で計算する。

    入力は ``EarlyStage`` のトークンと CLS、選んだ区画と残りの区画の番号。区画は
    ``cell`` 四方のパッチで、窓の順、窓の中の順に番号をつける。出力は、選んだ区画の
    正規化済み特徴 ``(出力ブロック, 選んだ区画のパッチ, 次元)``。
    """

    def __init__(self, vit: Any, split: int, cell: int, out_blocks: tuple[int, ...]) -> None:
        super().__init__()
        self.blocks = vit.blocks[split : max(out_blocks) + 1]
        self.norm = vit.norm
        self.outputs = tuple(number - split for number in out_blocks)
        self.group = cell * cell
        self.heads = vit.blocks[0].attn.num_heads

    def _attend(self, attn: Any, x: Any, bias: Any) -> Any:
        count, dim = x.shape[1:]
        qkv = attn.qkv(x).reshape(1, count, 3, self.heads, dim // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        return attn.proj(out.transpose(1, 2).reshape(1, count, dim))

    def forward(self, tokens: Any, cls: Any, chosen: Any, rest: Any) -> Any:
        dim = tokens.shape[-1]
        cells = tokens.reshape(-1, self.group, dim)
        fine = cells.index_select(0, chosen).reshape(1, -1, dim)
        coarse = cells.index_select(0, rest).mean(1)[None]
        end = 1 + fine.shape[1]
        # まとめたトークンは、まとめたパッチの数に応じて重く参照する。
        area = torch.full((rest.shape[0],), math.log(self.group))
        bias = torch.cat((torch.zeros(end), area))[None, None, None]
        x = torch.cat((cls, fine, coarse), dim=1)
        outputs = []
        for number, block in enumerate(self.blocks):
            x = x + block.ls1(self._attend(block.attn, block.norm1(x), bias))
            x = x + block.ls2(block.mlp(block.norm2(x)))
            if number in self.outputs:
                outputs.append(F.normalize(self.norm(x[:, 1:end]), dim=-1))
        return torch.cat(outputs)


class PixelEmbedding(nn.Module):
    """0〜255 の BGR 画素の並び ``(数, 588, 1, 1)`` を、パッチの特徴へ変換する。

    元の畳み込みに、RGB への並べ替えと画素の正規化を織り込んだもの。
    """

    def __init__(self, patch: Any) -> None:
        super().__init__()
        mean = torch.tensor(PIXEL_MEAN).reshape(1, 3, 1, 1)
        std = torch.tensor(PIXEL_STD).reshape(1, 3, 1, 1)
        weight, bias = patch.weight.data, patch.bias.data
        flat = (weight / (255 * std)).flip(1).permute(0, 2, 3, 1).reshape(len(weight), -1)
        self.project = nn.Conv2d(flat.shape[1], flat.shape[0], 1)
        self.project.weight.data = flat[:, :, None, None].contiguous()
        self.project.bias.data = bias - (weight * mean / std).sum((1, 2, 3))

    def forward(self, pixels: Any) -> Any:
        return self.project(pixels).flatten(1)


class FocusStage(nn.Module):
    """選んだ窓だけを、最初のブロックから詳細に計算する。

    入力は ``split_pixels`` の結果。パッチの変換は線形なので、残りの窓は、画素を先に
    平均してから変換しても、変換してから平均するのと同じ値になる。
    """

    def __init__(self, model: Any, late: LateStage) -> None:
        super().__init__()
        self.embed = PixelEmbedding(model.patch)
        self.late = late
        position = model.position
        pooled = position.reshape(late.windows, late.cells, late.group, position.shape[-1])
        self.register_buffer("cls", model.cls.clone())
        self.register_buffer("fine_position", position.clone())
        self.register_buffer("coarse_position", pooled.mean(2).clone())

    def forward(self, fine: Any, coarse: Any, chosen: Any, rest: Any, inverse: Any) -> Any:
        fine_position = self.fine_position.index_select(0, chosen)
        coarse_position = self.coarse_position.index_select(0, rest)
        return self.late.run(
            self.embed(fine).reshape(fine_position.shape) + fine_position,
            self.embed(coarse).reshape(coarse_position.shape) + coarse_position,
            self.cls,
            chosen,
            rest,
            inverse,
        )


def split_pixels(
    image: Any, chosen: Any, rest: Any, pool: Any = None, cell: int = 4
) -> tuple[Any, Any]:
    """格子に合う大きさの uint8 画像から、``FocusStage`` に渡す画素を作る。

    選んだ窓は全パッチの画素を、残りの窓は ``cell`` 四方のパッチごとに平均した画素を返す。
    ``pool`` に ``ThreadPoolExecutor`` を渡すと並列に計算する。
    """
    import numpy as np

    size, step = 16 * PATCH, 3 * PATCH
    cols, side = image.shape[1] // size, 16 // cell

    def shrink(top: int) -> Any:
        rows = image[top : top + size].reshape(side, cell, PATCH, -1)
        total = rows[:, 0].astype(np.uint16)
        for number in range(1, cell):
            total += rows[:, number]
        parts = total.reshape(side, PATCH, cols * side, cell, step)
        total = parts[:, :, :, 0].copy()
        for number in range(1, cell):
            total += parts[:, :, :, number]
        cells = total.reshape(side, PATCH, cols, side, step).transpose(2, 0, 3, 1, 4)
        return cells.astype(np.float32).reshape(cols, side * side, -1, 1, 1) / cell**2

    def cut(window: int) -> Any:
        top, left = window // cols * size, window % cols * size
        part = image[top : top + size, left : left + size]
        part = part.reshape(side, cell, PATCH, side, cell, step).transpose(0, 3, 1, 4, 2, 5)
        return part.astype(np.float32).reshape(256, -1, 1, 1)

    each = map if pool is None else pool.map
    coarse = np.concatenate(list(each(shrink, range(0, image.shape[0], size))))[rest]
    fine = np.concatenate(list(each(cut, chosen)))
    return fine, coarse.reshape(-1, *coarse.shape[2:])


def scout_grid(grid: tuple[int, int], whole: int = 32, window: int = 16) -> tuple[int, int]:
    """窓を選ぶための縮小画像の格子。元の大きさと全体画像 ``whole`` の、ちょうど中間（相乗平均）。"""
    rows, cols = (max(2, round(math.sqrt(side * whole) / window)) * window for side in grid)
    return rows, cols


def build_focus_vit(
    vit: Any,
    grid: tuple[int, int],
    *,
    window: int = 16,
    cell: int = 4,
    out_blocks: tuple[int, ...] = (3, 7, 11),
    weigh_area: bool = True,
) -> FocusStage:
    """全ブロックで、選んだ窓は詳細に、残りの窓は粗く計算するモデルを作る。

    ``weigh_area`` が真なら、まとめたトークンを、まとめたパッチの数に応じて重く参照する。
    """
    if window != 16:
        raise ValueError("window は 16 だけに対応しています")
    model = build_pyramid_vit(vit, grid, window=window, cell=cell, out_blocks=out_blocks)
    heads = vit.blocks[0].attn.num_heads
    late = LateStage(model, 0, grid, window, cell, out_blocks, heads, weigh_area)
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


def build_scout_vit(
    vit: Any,
    grid: tuple[int, int],
    *,
    split: int = 4,
    window: int = 16,
    cell: int = 4,
    out_blocks: tuple[int, ...] = (7, 11),
    refined: Any = None,
) -> tuple[EarlyStage, MixedStage]:
    """縮小画像の全パッチを計算する前段と、怪しい区画だけを細かく計算する後段を返す。

    ``refined`` には、粗さの混ざる入力に合わせて再学習した ViT を渡せる。後段だけに使う。
    """
    if not 0 < split <= min(out_blocks):
        raise ValueError("split は 1 以上、かつ最初の出力ブロックより前にしてください")
    late = MixedStage(refined or vit, split, cell, out_blocks)
    model = build_pyramid_vit(vit, grid, window=window, cell=cell, out_blocks=out_blocks)
    return EarlyStage(model, split).eval(), late.eval()


def window_order(chosen: Any, windows: int) -> tuple[Any, Any, Any]:
    """選んだ窓番号から、後段の入力 ``(chosen, rest, inverse)`` を作る。"""
    import numpy as np

    chosen = np.sort(np.asarray(chosen, dtype=np.int64))
    rest = np.setdiff1d(np.arange(windows, dtype=np.int64), chosen)
    return chosen, rest, np.argsort(np.concatenate((chosen, rest))).astype(np.int64)
