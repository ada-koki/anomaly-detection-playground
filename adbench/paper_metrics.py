"""論文比較用の閾値非依存メトリクス（AP / F1-max / AUPRO）。

異常検知の論文では AUROC に加えて次の値が標準的に報告される。

- 画像: AP（average precision）、F1-max（全閾値での F1 の最大値）
- 画素: AP、F1-max、AUPRO（FPR 0〜30% の PRO 曲線下面積を 0.3 で割った値）

F1-max は test 上で最良の閾値を選ぶ値なので「運用時の F1」ではない。
AUPRO は MVTec AD の公式評価と同じ定義（連結成分は8近傍、成分ごとの再現率の平均）で、
閾値を間引かずに計算する。numpy / scipy は関数内で遅延 import する。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

AUPRO_FPR_LIMIT = 0.3


def _tie_ends(sorted_scores: Any) -> Any:
    """降順スコアで、同値グループの末尾だけを True にする。"""
    import numpy as np

    ends = np.ones(sorted_scores.size, dtype=bool)
    ends[:-1] = sorted_scores[1:] != sorted_scores[:-1]
    return ends


def _ap_and_f1max(tp: Any, predicted: Any, positives: float) -> tuple[float, float]:
    import numpy as np

    precision = tp / predicted
    recall = tp / positives
    ap = float(np.sum(np.diff(recall, prepend=0.0) * precision))
    f1max = float(np.max(2.0 * tp / (predicted + positives)))
    return ap, f1max


def ranking_metrics(scores: Any, targets: Any) -> dict[str, float | None]:
    """スコアと0/1ラベルから AP と F1-max を返す（単一クラスなら None）。"""
    import numpy as np

    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(targets).reshape(-1) > 0
    if values.size != labels.size:
        raise ValueError("scores と targets の件数が一致しません")
    positives = int(labels.sum())
    if positives == 0 or positives == labels.size:
        return {"ap": None, "f1max": None}
    order = np.argsort(-values, kind="stable")
    ends = _tie_ends(values[order])
    tp = np.cumsum(labels[order])[ends].astype(np.float64)
    predicted = np.flatnonzero(ends).astype(np.float64) + 1.0
    ap, f1max = _ap_and_f1max(tp, predicted, float(positives))
    return {"ap": ap, "f1max": f1max}


def region_weights(masks: Sequence[Any]) -> tuple[list[Any], int]:
    """各欠陥画素に「1 / その連結成分の画素数」を割り当てる。

    Returns:
        ``(画像ごとの float64 重み配列, 連結成分の総数)``。
    """
    import numpy as np
    from scipy.ndimage import label

    structure = np.ones((3, 3), dtype=int)
    weights: list[Any] = []
    total = 0
    for mask in masks:
        binary = np.asarray(mask) > 0
        labelled, count = label(binary, structure=structure)
        weight = np.zeros(binary.shape, dtype=np.float64)
        if count:
            sizes = np.bincount(labelled.reshape(-1), minlength=count + 1)
            weight[binary] = 1.0 / sizes[labelled[binary]]
        weights.append(weight)
        total += int(count)
    return weights, total


def pixel_metrics(
    maps: Any,
    masks: Sequence[Any],
    *,
    fpr_limit: float = AUPRO_FPR_LIMIT,
) -> dict[str, Any]:
    """画素の AP / F1-max / AUPRO を1回のソートで計算する。

    Args:
        maps: 全画像の anomaly_map を連結した1次元 float32 配列。
        masks: 画像ごとの2次元マスク（``maps`` と同じ順序・同じ画素数）。
        fpr_limit: PRO 曲線を積分する FPR の上限。

    Returns:
        ``ap`` / ``f1max`` / ``aupro`` / ``region_count``。欠陥画素または
        正常画素が無い場合、値は ``None``。
    """
    import numpy as np

    if not 0 < fpr_limit <= 1:
        raise ValueError("fpr_limit には0より大きく1以下の値を指定してください")
    scores = np.asarray(maps, dtype=np.float32).reshape(-1)
    total_pixels = sum(int(np.asarray(mask).size) for mask in masks)
    if total_pixels != scores.size:
        raise ValueError("maps と masks の画素数が一致しません")

    weights, regions = region_weights(masks)
    if regions == 0:
        return {"ap": None, "f1max": None, "aupro": None, "region_count": 0}
    weight = np.concatenate([item.reshape(-1) for item in weights])
    del weights
    positives = int(np.count_nonzero(weight))
    negatives = scores.size - positives
    if negatives == 0:
        return {"ap": None, "f1max": None, "aupro": None, "region_count": regions}

    order = np.argsort(-scores)
    ends = _tie_ends(scores[order])
    weight = weight[order]
    del order
    predicted = np.flatnonzero(ends).astype(np.float64) + 1.0
    tp = np.cumsum(weight > 0)[ends].astype(np.float64)
    pro = np.cumsum(weight)[ends] / regions
    del weight, ends
    ap, f1max = _ap_and_f1max(tp, predicted, float(positives))

    fpr = np.concatenate(([0.0], (predicted - tp) / negatives))
    pro = np.concatenate(([0.0], pro))
    inside = int(np.searchsorted(fpr, fpr_limit, side="right"))
    x = fpr[:inside]
    y = pro[:inside]
    if inside < fpr.size and x[-1] < fpr_limit:
        # 上限の FPR ちょうどの点を線形補間で足す。
        ratio = (fpr_limit - x[-1]) / (fpr[inside] - x[-1])
        x = np.append(x, fpr_limit)
        y = np.append(y, y[-1] + ratio * (pro[inside] - y[-1]))
    aupro = float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0) / fpr_limit)
    return {"ap": ap, "f1max": f1max, "aupro": aupro, "region_count": regions}
