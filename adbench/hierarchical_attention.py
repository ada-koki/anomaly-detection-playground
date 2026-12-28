"""高解像度入力向けの階層 Attention（学習済み ViT の重みをそのまま使う）。

富士通が Spatial PHOTON として公開した説明（近傍は詳細に、離れた領域は集約して
参照する）を参考にした独自実装であり、PHOTON の再現ではない。公開情報にある
「関連性の高い遠方パッチだけ詳細に処理する」仕組みは含まない。

- パッチ格子を ``window`` 四方の窓に分け、窓の周囲 ``halo`` パッチまでは
  元のトークンをそのまま参照する。
- それより遠い領域は ``stride`` 四方ごとに key / value を平均した代表トークンを
  参照する。代表トークンは元の画素数ぶんの重みを持つよう ``log(個数)`` を
  logit に足す（全パッチの key / value が等しければ厳密な Attention と一致する）。
- CLS / register トークンは全パッチを厳密に参照する。

再学習は不要だが近似なので、精度は必ず元の Attention と比較する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HierarchicalConfig:
    """階層 Attention の設定（単位はすべてパッチ）。"""

    window: int = 16
    halo: int = 8
    stride: int = 4

    def __post_init__(self) -> None:
        if self.stride < 1 or self.window < 1 or self.halo < 0:
            raise ValueError("window / stride は1以上、halo は0以上にしてください")
        if self.window % self.stride or self.halo % self.stride:
            raise ValueError("window と halo は stride の倍数にしてください")


def attention_pairs(grid: tuple[int, int], config: HierarchicalConfig) -> tuple[int, int]:
    """``(厳密な Attention のスコア数, 階層 Attention のスコア数)`` を返す（1 head 分）。"""
    height, width = grid
    total = 0
    for y0, y1, x0, x1, ly0, ly1, lx0, lx1 in _windows(grid, config):
        far = _cells(height, config.stride) * _cells(width, config.stride) - (
            _cells(ly1 - ly0, config.stride) * _cells(lx1 - lx0, config.stride)
        )
        total += (y1 - y0) * (x1 - x0) * ((ly1 - ly0) * (lx1 - lx0) + far)
    return (height * width) ** 2, total


def _cells(length: int, stride: int) -> int:
    return -(-length // stride)


def _windows(grid: tuple[int, int], config: HierarchicalConfig) -> Any:
    height, width = grid
    for y0 in range(0, height, config.window):
        y1 = min(y0 + config.window, height)
        for x0 in range(0, width, config.window):
            x1 = min(x0 + config.window, width)
            yield (
                y0,
                y1,
                x0,
                x1,
                max(y0 - config.halo, 0),
                min(y1 + config.halo, height),
                max(x0 - config.halo, 0),
                min(x1 + config.halo, width),
            )


def hierarchical_attention(
    query: Any,
    key: Any,
    value: Any,
    grid: tuple[int, int],
    prefix: int,
    config: HierarchicalConfig,
) -> Any:
    """``(B, heads, prefix + H*W, d)`` の q / k / v から Attention 出力を計算する。"""
    import torch
    from torch.nn import functional as F  # noqa: N812

    batch, heads, tokens, dim = query.shape
    height, width = grid
    if tokens != prefix + height * width:
        raise ValueError("トークン数が prefix + H*W と一致しません")
    stride = config.stride

    def to_grid(tensor: Any) -> Any:
        return tensor[:, :, prefix:].reshape(batch, heads, height, width, dim)

    def pool(tensor: Any) -> Any:
        flat = tensor.permute(0, 1, 4, 2, 3).reshape(batch, heads * dim, height, width)
        pooled = F.avg_pool2d(flat, stride, stride, ceil_mode=True, count_include_pad=False)
        return pooled.reshape(batch, heads, dim, *pooled.shape[-2:]).permute(0, 1, 3, 4, 2)

    q_grid, k_grid, v_grid = to_grid(query), to_grid(key), to_grid(value)
    k_far, v_far = pool(k_grid), pool(v_grid)
    rows, cols = k_far.shape[2:4]
    row_sizes = torch.full((rows,), stride, device=query.device)
    row_sizes[-1] = height - stride * (rows - 1)
    col_sizes = torch.full((cols,), stride, device=query.device)
    col_sizes[-1] = width - stride * (cols - 1)
    log_sizes = (row_sizes[:, None] * col_sizes[None, :]).to(query.dtype).log()

    out = torch.empty_like(q_grid)
    for y0, y1, x0, x1, ly0, ly1, lx0, lx1 in _windows(grid, config):
        far = torch.ones((rows, cols), dtype=torch.bool, device=query.device)
        far[ly0 // stride : _cells(ly1, stride), lx0 // stride : _cells(lx1, stride)] = False
        near = (ly1 - ly0) * (lx1 - lx0)

        def gather(full: Any, fine: Any, coarse: Any) -> Any:
            return torch.cat(
                (
                    full[:, :, :prefix],
                    fine[:, :, ly0:ly1, lx0:lx1].reshape(batch, heads, near, dim),
                    coarse[:, :, far],
                ),
                dim=2,
            )

        bias = torch.cat((log_sizes.new_zeros(prefix + near), log_sizes[far]))
        result = F.scaled_dot_product_attention(
            q_grid[:, :, y0:y1, x0:x1].reshape(batch, heads, -1, dim),
            gather(key, k_grid, k_far),
            gather(value, v_grid, v_far),
            attn_mask=bias.expand((y1 - y0) * (x1 - x0), -1),
        )
        out[:, :, y0:y1, x0:x1] = result.reshape(batch, heads, y1 - y0, x1 - x0, dim)

    patches = out.reshape(batch, heads, height * width, dim)
    if not prefix:
        return patches
    head = F.scaled_dot_product_attention(query[:, :, :prefix], key, value)
    return torch.cat((head, patches), dim=2)


def apply_hierarchical_attention(vit: Any, config: HierarchicalConfig) -> Any:
    """timm の ViT（DINOv2 など絶対位置埋め込みのもの）の Attention を置き換える。

    格子の形は patch_embed への入力サイズから毎回求める。局所領域が格子全体を
    覆う小さい入力では、元の Attention と同じ結果になる。
    """
    from timm.layers.attention import Attention

    for block in vit.blocks:
        if type(block.attn) is not Attention:
            raise TypeError(
                f"{type(block.attn).__name__} には未対応です（timm の Attention のみ対応）"
            )

    state: dict[str, tuple[int, int]] = {}
    patch_h, patch_w = vit.patch_embed.patch_size

    def remember_grid(_module: Any, inputs: Any) -> None:
        height, width = inputs[0].shape[-2:]
        state["grid"] = (height // patch_h, width // patch_w)

    vit.patch_embed.register_forward_pre_hook(remember_grid)
    prefix = vit.num_prefix_tokens

    def make_forward(attn: Any) -> Any:
        def forward(x: Any, attn_mask: Any = None, is_causal: bool = False) -> Any:
            if attn_mask is not None or is_causal:
                raise ValueError("階層 Attention は attn_mask / is_causal に未対応です")
            batch, tokens, _ = x.shape
            qkv = attn.qkv(x).reshape(batch, tokens, 3, attn.num_heads, attn.head_dim)
            query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            query, key = attn.q_norm(query), attn.k_norm(key)
            out = hierarchical_attention(query, key, value, state["grid"], prefix, config)
            out = out.transpose(1, 2).reshape(batch, tokens, attn.attn_dim)
            return attn.proj_drop(attn.proj(attn.norm(out)))

        return forward

    for block in vit.blocks:
        block.attn.forward = make_forward(block.attn)
    return vit
