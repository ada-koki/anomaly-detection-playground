"""登録する良品に、照明・位置・ピントの無作為な変化を加える。

検査のときの照明や置き方が登録のときと少し違っても、良品を不良と間違えにくくする。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


Range = tuple[float, float]


@dataclass(frozen=True)
class Variation:
    """加える変化の範囲。範囲の中から、画像ごとに無作為に選ぶ。

    None にした変化は加えない。全部 None なら、元の画像のまま登録するのと同じになる。
    ピクセルは、登録に渡す画像（縮小する前）で数える。

    Attributes:
        share: 登録する良品のうち、変化を加える割合（0〜1）。5 枚ずつの組で選ぶ。
        brightness: 画像全体の明るさの倍率。
        color: 赤と青それぞれの明るさの倍率。
        slope: 照明の傾き。画像の右端の倍率で、左端は反対側に同じだけ変わる
            （右端が 1.2 倍なら左端は 0.8 倍）。
        shift: 縦横それぞれの位置ずれ（ピクセル）。
        rotation: 回転（度）。
        shadow: 影の中の明るさの倍率。
        shadow_chance: 影を付ける確率（0〜1）。
        blur: ガウスぼかしの標準偏差（ピクセル）。
        blur_chance: ぼかす確率（0〜1）。
        noise: ノイズの標準偏差（256 階調の値）。
        noise_chance: ノイズを加える確率（0〜1）。
    """

    share: float = 0.5
    brightness: Range | None = (0.8, 1.2)
    color: Range | None = (0.93, 1.07)
    slope: Range | None = (0.8, 1.2)
    shift: Range | None = (-30, 30)
    rotation: Range | None = (-3, 3)
    shadow: Range | None = (0.65, 0.9)
    shadow_chance: float = 0.5
    blur: Range | None = (0.4, 2.0)
    blur_chance: float = 0.5
    noise: Range | None = (1, 8)
    noise_chance: float = 0.5

    def __post_init__(self) -> None:
        for name in ("share", "shadow_chance", "blur_chance", "noise_chance"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} は 0〜1 で指定してください")
        for name in ("brightness", "color", "slope", "shift", "rotation", "shadow", "blur",
                     "noise"):
            limits = getattr(self, name)
            if limits is None:
                continue
            low, high = limits
            if low > high or (low < 0 and name not in ("shift", "rotation")):
                raise ValueError(f"{name} は（小さい値, 大きい値）で指定してください")

    def applies_to(self, number: int) -> bool:
        """number 番目（0 始まり）の良品に変化を加えるか。5 枚ずつの組を share の割合で選ぶ。"""
        group = number // 5
        return math.ceil((group + 1) * self.share) > math.ceil(group * self.share)


def vary(image: Any, rng: Any, variation: Variation = Variation()) -> Any:
    """BGR uint8 画像に、明るさ・色・照明の傾き・影・位置・ぼけ・ノイズの変化を加える。"""
    import cv2
    import numpy as np

    v = variation
    height, width = image.shape[:2]

    def pick(limits: Range | None, off: float) -> float:
        return off if limits is None else rng.uniform(*limits)

    x = np.arange(width, dtype=np.float32)[None] / width
    y = np.arange(height, dtype=np.float32)[:, None] / height
    blue, red = pick(v.color, 1), pick(v.color, 1)
    slope = pick(v.slope, 1) - 1
    light = pick(v.brightness, 1) * (1 + slope * (2 * x - 1)) * np.ones_like(y)
    if v.shadow is not None and rng.random() < v.shadow_chance:
        # 画像を横切る直線の片側を暗くする。境目は少しぼかす。
        angle = rng.uniform(0, 2 * np.pi)
        side = x * np.cos(angle) + y * np.sin(angle) - rng.uniform(-0.5, 0.8)
        light *= 1 - (1 - rng.uniform(*v.shadow)) / (1 + np.exp(-side / rng.uniform(0.01, 0.06)))
    gain = (light[..., None] * np.array([blue, 1, red])).astype(np.float32)
    image = np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    move = cv2.getRotationMatrix2D((width / 2, height / 2), pick(v.rotation, 0), 1)
    move[:, 2] += pick(v.shift, 0), pick(v.shift, 0)
    image = cv2.warpAffine(image, move, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    if v.blur is not None and rng.random() < v.blur_chance:
        sigma = rng.uniform(*v.blur)
        if sigma > 0:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
    if v.noise is not None and rng.random() < v.noise_chance:
        noise = rng.normal(0, rng.uniform(*v.noise), image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image
