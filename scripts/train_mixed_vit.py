"""粗いトークンと細かいトークンが混ざる入力でも、元の DINOv2 と同じ特徴を出すように再学習する。

前半のブロックは全パッチを計算し、後半では、一部の区画（4×4 パッチ）だけを細かく、残りを
2×2 か 4×4 パッチごとの平均で計算する。後半のブロックだけを、全パッチを計算した元の DINOv2 の
特徴に近づける。欠陥の画像やラベルは使わない。GPU なしで動く。

例::

    python scripts/train_mixed_vit.py --images 'photos/*.jpg' --images 'VisA/*/train/good/*' \
        --minutes 40 --output artifacts/mixed_vit.pt
    python scripts/run_pyramid.py export --scout-weights artifacts/mixed_vit.pt ...
"""

from __future__ import annotations

import argparse
import copy
import glob
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SIZE = 336  # 学習に使う切り出しの一辺（px）
GRID = SIZE // 14
CELL = 4
SPLIT = 4
OUT_BLOCKS = (7, 11)
BUFFER = 12  # 読んだ画像をためて、混ぜながら何度か切り出す枚数


def cell_order(size: int) -> Any:
    """区画、まとめる組、組の中の順に並べたパッチ番号 ``(区画, 組, size * size)``。"""
    cells, groups = GRID // CELL, CELL // size
    index = torch.arange(GRID * GRID).view(cells, groups, size, cells, groups, size)
    return index.permute(0, 3, 1, 4, 2, 5).reshape(cells**2, groups**2, size**2)


class MixedViT(nn.Module):
    """粗さの混ざる入力を計算する DINOv2。粗い所の特徴も、まとめる前との差を足して戻す。"""

    def __init__(self, vit: Any) -> None:
        super().__init__()
        self.vit = vit
        dim = vit.embed_dim
        self.restore = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in OUT_BLOCKS)
        for layer in self.restore:
            nn.init.eye_(layer.weight)

    def trainable(self) -> list[Any]:
        return [*self.vit.blocks[SPLIT:].parameters(), *self.restore.parameters()]

    def early(self, image: Any) -> Any:
        x = self.vit.norm_pre(self.vit._pos_embed(self.vit.patch_embed(image)))
        for block in self.vit.blocks[:SPLIT]:
            x = block(x)
        return x

    def full(self, x: Any) -> list[Any]:
        """全パッチを計算した特徴（学習の目標）。"""
        outputs = []
        for number, block in enumerate(self.vit.blocks[SPLIT:], SPLIT):
            x = block(x)
            if number in OUT_BLOCKS:
                outputs.append(F.normalize(self.vit.norm(x[:, 1:]).float(), dim=-1))
        return outputs

    def mixed(self, x: Any, chosen: Any, size: int) -> list[Any]:
        """区画 ``chosen`` 以外を ``size`` 四方の平均で計算した特徴。"""
        batch, dim = x.shape[0], x.shape[2]
        order = cell_order(size)
        selected = torch.zeros(batch, len(order), dtype=torch.bool).scatter_(1, chosen, True)
        numbers = torch.arange(len(order)).expand(batch, -1)
        fine_index = order[numbers[selected].view(batch, -1)].reshape(batch, -1)
        coarse_index = order[numbers[~selected].view(batch, -1)].reshape(batch, -1)
        place = torch.cat((fine_index, coarse_index), 1)[..., None].expand(-1, -1, dim)

        patches = x[:, 1:].gather(1, place)
        fine, rest = patches.split([fine_index.shape[1], coarse_index.shape[1]], 1)
        groups = rest.view(batch, -1, size**2, dim)
        coarse = groups.mean(2)
        delta = groups - coarse[:, :, None]
        end = 1 + fine.shape[1]
        x = torch.cat((x[:, :1], fine, coarse), 1)
        bias = torch.zeros(1, 1, 1, x.shape[1], dtype=x.dtype)
        bias[..., end:] = 2 * math.log(size)
        outputs, layers = [], iter(self.restore)
        for number, block in enumerate(self.vit.blocks[SPLIT:], SPLIT):
            x = x + block.ls1(self._attend(block.attn, block.norm1(x), bias))
            x = x + block.ls2(block.mlp(block.norm2(x)))
            if number in OUT_BLOCKS:
                restored = (x[:, end:, None] + next(layers)(delta)).reshape(batch, -1, dim)
                patches = torch.cat((x[:, 1:end], restored), 1)
                patches = torch.zeros_like(patches).scatter(1, place, patches)
                outputs.append(F.normalize(self.vit.norm(patches).float(), dim=-1))
        return outputs

    @staticmethod
    def _attend(attn: Any, x: Any, bias: Any) -> Any:
        batch, count, dim = x.shape
        qkv = attn.qkv(x).reshape(batch, count, 3, attn.num_heads, -1)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        return attn.proj(out.transpose(1, 2).reshape(batch, count, dim))


class Crops(torch.utils.data.IterableDataset):
    """画像の組を同じ割合で混ぜ、大きさ・向き・明るさ・色を変えて切り出す。"""

    def __init__(self, groups: list[list[str]]) -> None:
        self.groups = groups

    def __iter__(self) -> Any:
        import cv2

        cv2.setNumThreads(1)
        rng = np.random.default_rng(torch.initial_seed() % 2**32)
        smallest = int(SIZE * 0.7)

        def read() -> Any:
            while True:
                paths = self.groups[rng.integers(len(self.groups))]
                image = cv2.imread(paths[rng.integers(len(paths))])
                if image is not None and min(image.shape[:2]) >= smallest:
                    return image

        images = [read() for _ in range(BUFFER)]
        while True:
            number = rng.integers(BUFFER)
            crop = self._crop(images[number], smallest, rng)
            if rng.random() < 0.15:
                images[number] = read()
            yield torch.from_numpy(crop).permute(2, 0, 1)

    @staticmethod
    def _crop(image: Any, smallest: int, rng: Any) -> Any:
        import cv2

        height, width = image.shape[:2]
        side = int(np.exp(rng.uniform(np.log(smallest), np.log(min(height, width) + 1))))
        side = min(side, height, width)
        top, left = rng.integers(height - side + 1), rng.integers(width - side + 1)
        method = cv2.INTER_AREA if side > SIZE else cv2.INTER_CUBIC
        crop = cv2.resize(
            image[top : top + side, left : left + side], (SIZE, SIZE), interpolation=method
        )
        crop = np.rot90(crop[:, :: rng.choice([-1, 1])], rng.integers(4)).astype(np.float32)
        crop = crop * rng.uniform(0.7, 1.3) * rng.uniform(0.9, 1.1, 3)
        if rng.random() < 0.3:
            # 別の場所の模様を貼り、周りと違う見た目も学ばせる。
            rows, cols = rng.integers(8, 80, 2)
            y, x = rng.integers(SIZE - 80, size=2)
            moved = np.roll(crop, rng.integers(SIZE, size=2), (0, 1)) * rng.uniform(0.4, 1.6)
            crop = crop.copy()
            crop[y : y + rows, x : x + cols] = moved[y : y + rows, x : x + cols]
        return np.ascontiguousarray(np.clip(crop, 0, 255)[:, :, ::-1], dtype=np.float32)


def choose_cells(batch: int, rng: Any) -> Any:
    """細かく計算する区画を選ぶ。欠陥のように、ある点の周りに固まりやすくする。"""
    side = GRID // CELL
    steps = torch.arange(side)
    places = torch.stack(torch.meshgrid(steps, steps, indexing="ij"), -1).view(1, -1, 2)
    distance = (places - torch.rand(batch, 1, 2) * side).norm(dim=-1)
    order = (distance * rng.uniform(0, 0.5) + torch.rand(batch, side**2)).argsort(1)
    return order[:, : int(rng.integers(2, 15))]


def distillation_loss(target: list[Any], actual: list[Any], chosen: Any) -> Any:
    """細かい所と粗い所の、特徴の向きのずれ。粗い所は半分の重みにする。"""
    patches = cell_order(1)[chosen].reshape(len(chosen), -1)
    fine = torch.zeros(len(chosen), GRID * GRID, dtype=torch.bool).scatter_(1, patches, True)
    gaps = [1 - (a * b).sum(-1) for a, b in zip(target, actual, strict=True)]
    return sum(gap[fine].mean() + 0.5 * gap[~fine].mean() for gap in gaps)


def main() -> int:
    import timm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="append", required=True,
                        help="学習に使う画像の glob。複数回指定すると、同じ割合で混ぜる")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=40)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--encoder", default="vit_small_patch14_dinov2")
    args = parser.parse_args()
    groups = [sorted(glob.glob(pattern)) for pattern in args.images]
    if not all(groups):
        raise SystemExit("学習用の画像が見つかりません")

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    vit = timm.create_model(args.encoder, pretrained=True, dynamic_img_size=True)
    model = MixedViT(vit).requires_grad_(False)
    teacher = copy.deepcopy(model).eval()
    # 途中の重みを平均したものを保存する。
    average = copy.deepcopy(model).eval()
    weights = [weight.requires_grad_(True) for weight in model.trainable()]
    optimizer = torch.optim.AdamW(
        [
            {"params": [w for w in weights if w.ndim > 1], "weight_decay": 0.02},
            {"params": [w for w in weights if w.ndim < 2], "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
    )
    loader = torch.utils.data.DataLoader(Crops(groups), batch_size=args.batch, num_workers=1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    start, smooth = time.time(), None
    for step, crops in enumerate(loader, 1):
        progress = (time.time() - start) / (args.minutes * 60)
        if progress >= 1:
            break
        decay = 0.1 + 0.9 * (0.5 + 0.5 * math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * min(1, step / 100) * decay
        chosen, size = choose_cells(len(crops), rng), int(rng.choice([2, 4, 4]))
        with torch.autocast("cpu", torch.bfloat16):
            with torch.no_grad():
                early = teacher.early((crops / 255 - mean) / std)
                target = teacher.full(early)
            actual = model.mixed(early, chosen, size)
        loss = distillation_loss(target, actual, chosen)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        keep = min(0.998, step / (step + 20))
        with torch.no_grad():
            for old, new in zip(average.trainable(), weights, strict=True):
                old.lerp_(new, 1 - keep)
        smooth = loss.item() if smooth is None else 0.98 * smooth + 0.02 * loss.item()
        if step % 100 == 0:
            print(f"{step * args.batch} 枚  損失 {smooth:.4f}", flush=True)
            torch.save(average.vit.state_dict(), args.output)
    torch.save(average.vit.state_dict(), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
