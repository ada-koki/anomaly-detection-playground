"""細長い部品の位置と向きをそろえる前処理。

明るさのしきい値で部品を取り出し、長い軸を水平に、太い端を左に向けて中央へ置く。
背景が一様で、部品が 1 つだけ写り、両端の太さが違う画像（ねじなど）を想定している。
"""

from __future__ import annotations

from typing import Any

WORK_SIZE = 512


def alignment_matrix(image: Any) -> Any:
    """BGR uint8 画像から、部品を画像中央・水平へ移す 2×3 のアフィン行列を求める。"""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    scale = WORK_SIZE / max(height, width)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    if border.mean() > 127:  # 画像の縁に多い側を背景とみなす
        mask = 255 - mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("画像から部品を取り出せませんでした")
    rows, cols = np.nonzero(labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())
    points = np.stack((cols, rows), axis=1).astype(np.float64)
    if len(points) < 3:
        raise ValueError("取り出した部品が小さすぎます")
    centre = points.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((points - centre).T))
    long_axis = axes[:, 1]
    along, across = (points - centre) @ long_axis, (points - centre) @ axes[:, 0]
    low, high = along.min(), along.max()
    end = 0.2 * (high - low)
    if across[along < low + end].std() < across[along > high - end].std():
        long_axis, low, high = -long_axis, -high, -low
    middle = (centre + long_axis * (low + high) / 2) / scale
    angle = float(np.degrees(np.arctan2(long_axis[1], long_axis[0])))
    matrix = cv2.getRotationMatrix2D((float(middle[0]), float(middle[1])), angle, 1.0)
    matrix[:, 2] += (width / 2 - middle[0], height / 2 - middle[1])
    return matrix


def align(image: Any, band: float = 1.0) -> tuple[Any, Any]:
    """向きをそろえ、中央の高さ ``band``（割合）だけを切り出す。

    Returns:
        ``(切り出した画像, 元画像からの変換行列)``。
    """
    import cv2

    if not 0 < band <= 1:
        raise ValueError("band は 0 より大きく 1 以下にしてください")
    height, width = image.shape[:2]
    cropped = max(1, round(height * band))
    matrix = alignment_matrix(image)
    matrix[1, 2] -= (height - cropped) / 2
    output = cv2.warpAffine(image, matrix, (width, cropped), borderMode=cv2.BORDER_REPLICATE)
    return output, matrix


def restore_map(heatmap: Any, matrix: Any, band_size: tuple[int, int], size: tuple[int, int]) -> Any:
    """そろえた画像の異常マップを、元画像 ``size``（高さ, 幅）の座標へ戻す。

    切り出しの外側は、異常マップの最小値で埋める。
    """
    import cv2

    low = float(heatmap.min())
    full = cv2.resize(heatmap, band_size[::-1], interpolation=cv2.INTER_LINEAR) - low
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return cv2.warpAffine(full, matrix, size[::-1], flags=flags) + low
