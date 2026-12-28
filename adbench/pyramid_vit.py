"""高解像度・CPU 推論向けの 3 段階 Attention ViT（学習済み DINOv2 の重みを使う）。

``hierarchical_attention`` と同じ「近くは詳細、遠くは集約」の考え方を、
OpenVINO で無駄なメモリコピーなしに動く形へ組み直したもの。富士通の Spatial
PHOTON の公開説明を参考にした独自実装であり、PHOTON の再現ではない。

各パッチは次の 3 段階を参照する（単位はパッチ）。

1. 自分の窓（``window`` 四方）は 1 パッチずつ
2. 隣接する 8 窓は ``cell`` 四方の平均
3. それ以外の窓は窓全体の平均 1 個

集約したトークンには ``log(個数)`` を logit に足す。CLS は CLS 自身と窓の平均だけを
参照する。トークンは最初から窓の順に並べ、最後に格子の順へ戻す。
"""

from __future__ import annotations

import math
from typing import Any

MASKED = -1e4


def neighbour_tables(rows: int, cols: int, window: int, cell: int) -> tuple[Any, Any]:
    """隣接窓の代表トークン番号と、logit に足すバイアスを作る。

    Returns:
        ``(index, bias)``。index は ``(窓数, 8 * 窓内セル数)``、bias は
        ``(窓数, 自窓 + 隣接セル + CLS + 全窓)``。範囲外と重複は ``MASKED``。
    """
    import torch

    windows, cells = rows * cols, (window // cell) ** 2
    own, ring = window * window, 8 * cells
    index = torch.zeros(windows, ring, dtype=torch.long)
    bias = torch.zeros(windows, own + ring + 1 + windows)
    bias[:, own : own + ring] = 2 * math.log(cell)
    bias[:, own + ring + 1 :] = 2 * math.log(window)
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    for current in range(windows):
        row, col = divmod(current, cols)
        bias[current, own + ring + 1 + current] = MASKED
        for slot, (dy, dx) in enumerate(offsets):
            part = slice(slot * cells, (slot + 1) * cells)
            if 0 <= row + dy < rows and 0 <= col + dx < cols:
                other = (row + dy) * cols + col + dx
                index[current, part] = torch.arange(other * cells, (other + 1) * cells)
                bias[current, own + ring + 1 + other] = MASKED
            else:
                bias[current, own + part.start : own + part.stop] = MASKED
    return index, bias


def build_pyramid_vit(
    vit: Any,
    grid: tuple[int, int],
    *,
    window: int = 16,
    cell: int = 4,
    out_blocks: tuple[int, ...] = (9, 11),
) -> Any:
    """timm の DINOv2（register なし）を、固定格子の 3 段階 Attention モデルへ変換する。

    Args:
        vit: ``dynamic_img_size=True`` で作った timm の ViT。
        grid: パッチ格子 ``(縦, 横)``。``window`` の倍数。
        window: 窓の一辺。``cell`` の倍数。
        cell: 隣接窓を集約する単位。
        out_blocks: 特徴を取り出すブロック番号（0 始まり）。

    Returns:
        ``(1, 3, H, W)`` から ``(len(out_blocks), H*W パッチ, 次元)`` の
        L2 正規化済み特徴を返す ``nn.Module``。
    """
    import torch
    from timm.layers import resample_abs_pos_embed
    from timm.layers.attention import Attention
    from torch import nn
    from torch.nn import functional as F  # noqa: N812

    height, width = grid
    if height % window or width % window or window % cell:
        raise ValueError("grid は window の倍数、window は cell の倍数にしてください")
    if vit.num_prefix_tokens != 1:
        raise ValueError("register トークンを持つモデルには未対応です")
    if any(type(block.attn) is not Attention for block in vit.blocks):
        raise TypeError("timm の標準 Attention を持つ ViT のみ対応です")
    if not out_blocks or max(out_blocks) >= len(vit.blocks):
        raise ValueError("out_blocks がブロック数の範囲外です")

    dim = vit.embed_dim
    heads = vit.blocks[0].attn.num_heads
    head_dim = dim // heads
    side = window // cell
    cells, own = side * side, window * window
    rows, cols = height // window, width // window
    windows = rows * cols

    def split_heads(x: Any) -> Any:
        return x.reshape(x.shape[0], x.shape[1], heads, head_dim).transpose(1, 2)

    class PyramidBlock(nn.Module):
        def __init__(self, block: Any) -> None:
            super().__init__()
            source = block.attn.qkv
            for position, name in enumerate(("query", "key", "value")):
                part = slice(position * dim, (position + 1) * dim)
                # query 側に 1/sqrt(d) を織り込み、推論時の掛け算を省く。
                scale = head_dim**-0.5 if name == "query" else 1.0
                linear = nn.Linear(dim, dim)
                linear.weight.data = source.weight.data[part].clone() * scale
                linear.bias.data = source.bias.data[part].clone() * scale
                setattr(self, name, linear)
            self.proj = block.attn.proj
            self.norm1, self.norm2, self.mlp = block.norm1, block.norm2, block.mlp
            self.ls1, self.ls2 = block.ls1, block.ls2

        def forward(self, x: Any, cls: Any, index: Any, bias: Any, cls_bias: Any) -> Any:
            tokens, cls_tokens = self.norm1(x), self.norm1(cls)
            near = tokens.reshape(windows, cells, cell * cell, dim).mean(2)
            far = torch.cat((cls_tokens, near.mean(1)[None]), dim=1)
            near = near.reshape(windows * cells, dim)
            far_key = split_heads(self.key(far))
            far_value = split_heads(self.value(far))

            def context(project: Any, coarse: Any) -> Any:
                ring = project(near).index_select(0, index).reshape(windows, -1, dim)
                return torch.cat(
                    (
                        split_heads(project(tokens)),
                        split_heads(ring),
                        coarse.expand(windows, -1, -1, -1),
                    ),
                    dim=2,
                )

            key = context(self.key, far_key)
            value = context(self.value, far_value)
            logits = split_heads(self.query(tokens)) @ key.transpose(-1, -2) + bias
            out = (logits.softmax(-1) @ value).transpose(1, 2).reshape(windows, own, dim)
            cls_logits = split_heads(self.query(cls_tokens)) @ far_key.transpose(-1, -2)
            cls_out = ((cls_logits + cls_bias).softmax(-1) @ far_value).transpose(1, 2)
            x = x + self.ls1(self.proj(out))
            cls = cls + self.ls1(self.proj(cls_out.reshape(1, 1, dim)))
            return x + self.ls2(self.mlp(self.norm2(x))), cls + self.ls2(
                self.mlp(self.norm2(cls))
            )

    class PyramidViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch = vit.patch_embed.proj
            self.norm = vit.norm
            self.blocks = nn.ModuleList(
                PyramidBlock(block) for block in vit.blocks[: max(out_blocks) + 1]
            )
            position = resample_abs_pos_embed(
                vit.pos_embed.data, (height, width), num_prefix_tokens=1
            )
            patches = position[:, 1:].transpose(1, 2).reshape(1, dim, height, width)
            index, bias = neighbour_tables(rows, cols, window, cell)
            cls_bias = torch.full((1 + windows,), 2 * math.log(window))
            cls_bias[0] = 0
            self.register_buffer("position", self.to_windows(patches).clone())
            self.register_buffer("cls", (vit.cls_token.data + position[:, :1]).clone())
            self.register_buffer("index", index.reshape(-1))
            self.register_buffer("bias", bias[:, None, None, :])
            self.register_buffer("cls_bias", cls_bias[None, None, None])

        def to_windows(self, x: Any) -> Any:
            x = x.reshape(1, dim, rows, side, cell, cols, side, cell)
            return x.permute(0, 2, 5, 3, 6, 4, 7, 1).reshape(windows, own, dim)

        def to_grid(self, x: Any) -> Any:
            x = x.reshape(rows, cols, side, side, cell, cell, dim)
            return x.permute(0, 2, 4, 1, 3, 5, 6).reshape(1, height * width, dim)

        def forward(self, image: Any) -> Any:
            x = self.to_windows(self.patch(image)) + self.position
            cls = self.cls
            outputs = []
            for number, block in enumerate(self.blocks):
                x, cls = block(x, cls, self.index, self.bias, self.cls_bias)
                if number in out_blocks:
                    outputs.append(F.normalize(self.to_grid(self.norm(x)), dim=-1))
            return torch.cat(outputs, dim=0)

    return PyramidViT().eval()
