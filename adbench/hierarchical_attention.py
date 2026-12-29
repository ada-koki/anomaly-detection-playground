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


@dataclass(frozen=True)
class _WindowBatch:
    """同じ形の窓をまとめた参照表（添字は prefix + 格子 + 代表トークンの連番）。"""

    query_rows: Any  # (窓数, 窓内パッチ数)
    context_rows: Any  # (窓数, 参照トークン数)
    bias: Any  # (窓数, 1, 1, 参照トークン数)


def build_plan(
    grid: tuple[int, int],
    prefix: int,
    config: HierarchicalConfig,
    max_windows: int = 16,
) -> list[_WindowBatch]:
    """格子の形だけで決まる参照表を作る。"""
    import torch

    height, width = grid
    stride = config.stride
    rows, cols = _cells(height, stride), _cells(width, stride)
    patch_ids = prefix + torch.arange(height * width).reshape(height, width)
    cell_ids = prefix + height * width + torch.arange(rows * cols).reshape(rows, cols)
    row_sizes = torch.full((rows,), float(stride))
    row_sizes[-1] = height - stride * (rows - 1)
    col_sizes = torch.full((cols,), float(stride))
    col_sizes[-1] = width - stride * (cols - 1)
    log_sizes = (row_sizes[:, None] * col_sizes[None, :]).log()

    groups: dict[tuple[int, int], list[tuple[Any, Any, Any]]] = {}
    for y0, y1, x0, x1, ly0, ly1, lx0, lx1 in _windows(grid, config):
        far = torch.ones((rows, cols), dtype=torch.bool)
        far[ly0 // stride : _cells(ly1, stride), lx0 // stride : _cells(lx1, stride)] = False
        query = patch_ids[y0:y1, x0:x1].reshape(-1)
        near = patch_ids[ly0:ly1, lx0:lx1].reshape(-1)
        context = torch.cat((torch.arange(prefix), near, cell_ids[far]))
        bias = torch.cat((torch.zeros(prefix + near.numel()), log_sizes[far]))
        groups.setdefault((query.numel(), context.numel()), []).append((query, context, bias))

    plan = []
    for items in groups.values():
        for start in range(0, len(items), max_windows):
            query, context, bias = (
                torch.stack(part) for part in zip(*items[start : start + max_windows])
            )
            plan.append(_WindowBatch(query, context, bias[:, None, None, :]))
    return plan


def hierarchical_attention(
    query: Any,
    key: Any,
    value: Any,
    key_far: Any,
    value_far: Any,
    prefix: int,
    plan: list[_WindowBatch],
) -> Any:
    """1画像分の Attention 出力を計算する。

    Args:
        query: ``(N, heads, d)``。N は prefix + 格子のパッチ数。
        key: ``(N, heads, d)``。
        value: ``(N, heads, d)``。
        key_far: 代表トークンの key ``(M, heads, d)``。
        value_far: 代表トークンの value ``(M, heads, d)``。
        prefix: CLS / register トークン数。
        plan: ``build_plan`` の結果。

    Returns:
        ``(N, heads, d)``。
    """
    import torch
    from torch.nn import functional as F  # noqa: N812

    heads, dim = query.shape[1:]
    context_key = torch.cat((key, key_far))
    context_value = torch.cat((value, value_far))

    def take(table: Any, ids: Any) -> Any:
        rows = table.index_select(0, ids.reshape(-1))
        return rows.reshape(*ids.shape, heads, dim).transpose(1, 2)

    out = torch.empty_like(query)
    for batch in plan:
        bias = batch.bias.to(query.dtype)
        result = F.scaled_dot_product_attention(
            take(query, batch.query_rows),
            take(context_key, batch.context_rows),
            take(context_value, batch.context_rows),
            attn_mask=bias.expand(-1, -1, batch.query_rows.shape[1], -1),
        )
        out[batch.query_rows.reshape(-1)] = result.transpose(1, 2).reshape(-1, heads, dim)
    if prefix:
        head = F.scaled_dot_product_attention(
            query[:prefix].transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
        )
        out[:prefix] = head.transpose(0, 1)
    return out


def apply_hierarchical_attention(vit: Any, config: HierarchicalConfig) -> Any:
    """timm の ViT（DINOv2 など絶対位置埋め込みのもの）の Attention を置き換える。

    格子の形は patch_embed への入力サイズから毎回求める。局所領域が格子全体を
    覆う小さい入力では、元の Attention と同じ結果になる。
    """
    import torch
    from timm.layers.attention import Attention
    from torch.nn import functional as F  # noqa: N812

    for block in vit.blocks:
        if type(block.attn) is not Attention:
            raise TypeError(
                f"{type(block.attn).__name__} には未対応です（timm の Attention のみ対応）"
            )

    state: dict[str, Any] = {}
    patch_h, patch_w = vit.patch_embed.patch_size
    prefix = vit.num_prefix_tokens

    def prepare(_module: Any, inputs: Any) -> None:
        height, width = inputs[0].shape[-2:]
        grid = (height // patch_h, width // patch_w)
        if state.get("grid") == grid and state["device"] == inputs[0].device:
            return
        device = inputs[0].device
        state["plan"] = [
            _WindowBatch(
                item.query_rows.to(device), item.context_rows.to(device), item.bias.to(device)
            )
            for item in build_plan(grid, prefix, config)
        ]
        state["grid"], state["device"] = grid, device

    vit.patch_embed.register_forward_pre_hook(prepare)

    def make_forward(attn: Any) -> Any:
        def project(x: Any) -> Any:
            qkv = attn.qkv(x).reshape(-1, 3, attn.num_heads, attn.head_dim)
            query, key, value = qkv.unbind(1)
            return attn.q_norm(query), attn.k_norm(key), value

        def forward(x: Any, attn_mask: Any = None, is_causal: bool = False) -> Any:
            if attn_mask is not None or is_causal:
                raise ValueError("階層 Attention は attn_mask / is_causal に未対応です")
            batch, tokens, channels = x.shape
            height, width = state["grid"]
            # key / value は x の線形変換なので、x を平均してから変換すれば
            # key / value の平均と一致する（q_norm / k_norm が無い場合）。
            patches = x[:, prefix:].reshape(batch, height, width, channels)
            pooled = F.avg_pool2d(
                patches.permute(0, 3, 1, 2),
                config.stride,
                config.stride,
                ceil_mode=True,
                count_include_pad=False,
            ).permute(0, 2, 3, 1)
            outputs = []
            for image, cells in zip(x, pooled):
                query, key, value = project(image)
                _, key_far, value_far = project(cells.reshape(-1, channels))
                outputs.append(
                    hierarchical_attention(
                        query, key, value, key_far, value_far, prefix, state["plan"]
                    )
                )
            out = torch.stack(outputs).reshape(batch, tokens, attn.attn_dim)
            return attn.proj_drop(attn.proj(attn.norm(out)))

        return forward

    for block in vit.blocks:
        block.attn.forward = make_forward(block.attn)
    return vit
