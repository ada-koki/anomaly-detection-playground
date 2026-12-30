"""画像の縁の色を背景とみなして、製品の写っている領域を求める。

背景の台にあるごみや傷を異常と数えないために使う。背景が一様で、製品が画像の縁に
かからない画像を想定している。縁にかかる品種（木目や布など）では使わない。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

HEIGHT = 480  # 領域を求めるときの画像の高さ
BORDER = 12  # 背景の色を調べる縁の幅
MARGIN = 5  # 領域を外側へ広げる幅
MIN_AREA = 0.003  # これより小さいかたまりは、ごみとみなす（画像の面積に対する割合）
MAX_BORDER = 0.1  # 縁のうち製品とみなした割合がこれを超えたら、使わない


def _lab(image: Any) -> Any:
    import cv2
    import numpy as np

    width = round(image.shape[1] * HEIGHT / image.shape[0])
    small = cv2.resize(image, (width, HEIGHT), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    return cv2.GaussianBlur(lab, (0, 0), 1.5)


def _border(values: Any) -> Any:
    import numpy as np

    sides = (values[:BORDER], values[-BORDER:], values[:, :BORDER], values[:, -BORDER:])
    return np.concatenate([side.reshape(-1, *values.shape[2:]) for side in sides])


def _otsu(values: Any) -> float:
    """2 つの山を最もよく分けるしきい値（大津の方法）。"""
    import numpy as np

    counts, edges = np.histogram(values, 256)
    share = counts / counts.sum()
    centers = (edges[1:] + edges[:-1]) / 2
    below, moment = np.cumsum(share), np.cumsum(share * centers)
    spread = (moment[-1] * below - moment) ** 2 / np.maximum(below * (1 - below), 1e-9)
    return float(centers[spread[:-1].argmax()])


@dataclass(frozen=True)
class ProductRegion:
    """背景の色（Lab）と、背景からの離れ具合のしきい値。"""

    color: Any
    scale: Any
    threshold: float

    @classmethod
    def fit(cls, images: Sequence[Any]) -> ProductRegion | None:
        """良品の BGR uint8 画像から背景の色を覚える。背景を見分けられなければ None。"""
        import numpy as np

        labs = [_lab(image) for image in images]
        border = np.concatenate([_border(lab) for lab in labs])
        color = np.median(border, axis=0)
        scale = 1.4826 * np.median(np.abs(border - color), axis=0) + 1
        region = cls(color, scale, 0.0)
        distances = [region._distance(lab) for lab in labs]
        sample = np.concatenate([distance[::4, ::4].reshape(-1) for distance in distances])
        threshold = float(np.expm1(_otsu(np.log1p(sample))))
        on_border = np.mean([(_border(distance) > threshold).mean() for distance in distances])
        return None if on_border > MAX_BORDER else cls(color, scale, threshold)

    def _distance(self, lab: Any) -> Any:
        import numpy as np

        return np.sqrt((((lab - self.color) / self.scale) ** 2).sum(axis=-1))

    def mask(self, image: Any) -> Any:
        """製品の領域が 1、背景が 0 の uint8 画像（高さ ``HEIGHT``）を返す。"""
        import cv2
        import numpy as np

        def disk(size: int) -> Any:
            return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

        found = (self._distance(_lab(image)) > self.threshold).astype(np.uint8)
        found = cv2.morphologyEx(found, cv2.MORPH_OPEN, disk(3))
        found = cv2.morphologyEx(found, cv2.MORPH_CLOSE, disk(9))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(found)
        large = stats[:, cv2.CC_STAT_AREA] >= MIN_AREA * found.size
        large[0] = False
        if not large.any():
            # 製品が見つからないときは、見逃さないように全体を検査する。
            return np.ones_like(found)
        found = large[labels].astype(np.uint8)
        # 製品の内側の穴は、製品の一部として検査する。
        outlines, _ = cv2.findContours(found, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = cv2.drawContours(np.zeros_like(found), outlines, -1, 1, -1)
        return cv2.dilate(filled, disk(2 * MARGIN + 1))
