"""登録する良品に、照明・位置・ピントの無作為な変化を加える。

検査のときの照明や置き方が登録のときと少し違っても、良品を不良と間違えにくくする。
"""

from __future__ import annotations

from typing import Any


def _gain(image: Any, gain: Any) -> Any:
    import numpy as np

    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def vary(image: Any, rng: Any) -> Any:
    """BGR uint8 画像に、明るさ・色・照明の傾き・影・位置・ぼけ・ノイズの変化を加える。"""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    x = np.arange(width, dtype=np.float32)[None] / width
    y = np.arange(height, dtype=np.float32)[:, None] / height
    color = np.array([rng.uniform(0.93, 1.07), 1, rng.uniform(0.93, 1.07)])
    slope = rng.uniform(-0.2, 0.2)
    light = rng.uniform(0.8, 1.2) * (1 + slope * (2 * x - 1)) * np.ones_like(y)
    if rng.random() < 0.5:
        angle = rng.uniform(0, 2 * np.pi)
        side = x * np.cos(angle) + y * np.sin(angle) - rng.uniform(-0.5, 0.8)
        light *= 1 - rng.uniform(0.1, 0.35) / (1 + np.exp(-side / rng.uniform(0.01, 0.06)))
    image = _gain(image, (light[..., None] * color).astype(np.float32))

    move = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-3, 3), 1)
    move[:, 2] += rng.uniform(-0.03, 0.03, 2) * (width, height)
    image = cv2.warpAffine(image, move, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (0, 0), width * rng.uniform(0.0004, 0.002))
    if rng.random() < 0.5:
        noise = rng.normal(0, rng.uniform(1, 8), image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
    return image
