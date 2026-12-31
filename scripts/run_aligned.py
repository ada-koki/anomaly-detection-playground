"""位置をそろえた製品向けの DINOv2 検知器を、変換・評価・速度計測する。

例::

    python scripts/run_aligned.py export --calibration 'datasets/MVTecAD/*/train/good/*.png' --models artifacts/aligned
    python scripts/run_aligned.py eval --models artifacts/aligned --data roi/product_a --mask roi/product_a/mask.png
    python scripts/run_aligned.py bench --models artifacts/aligned --data roi/product_a

``--data`` は MVTec 形式（train/good・test/good・test/不良名）で、位置をそろえて切り出した画像を置く。
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import statistics
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="OpenVINO モデル（float32 / int8）を作る")
    export.add_argument("--calibration", required=True, help="校正用の良品画像の glob")
    export.add_argument("--calibration-count", type=int, default=30)
    evaluate = commands.add_parser("eval", help="見逃しと誤検出を測る")
    bench = commands.add_parser("bench", help="1枚あたりの処理時間を測る")
    bench.add_argument("--repeats", type=int, default=9)
    for command in (evaluate, bench):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--precision", choices=("int8", "f32", "bf16"), default="int8")
        command.add_argument("--zoom", type=float, default=1.3, help="画像を何倍に拡大して見るか")
        command.add_argument("--reach", type=int, default=1, help="何パッチとなりまで比べるか")
        command.add_argument("--score-pixels", type=int, nargs="+", default=[2000, 6000],
                             help="スコアに使う面積（元の画像の画素数、複数可）")
        command.add_argument("--mask", type=Path, help="検査する所を白くした画像")
        command.add_argument("--threads", type=int, default=0)
    for command in (export, evaluate, bench):
        command.add_argument("--models", type=Path, required=True)
    return parser


def _detector(args: argparse.Namespace):
    import cv2

    from adbench.aligned_openvino import AlignedDetector

    mask = None
    if args.mask:
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise SystemExit(f"マスクを読めません: {args.mask}")
    detector = AlignedDetector(
        args.models,
        args.precision,
        zoom=args.zoom,
        reach=args.reach,
        score_pixels=tuple(args.score_pixels),
        mask=mask,
        threads=args.threads,
    )
    goods = sorted((args.data / "train" / "good").glob("*.png"))
    detector.fit([lambda path=path: cv2.imread(str(path)) for path in goods])
    return detector, len(goods)


def _evaluate(args: argparse.Namespace) -> dict:
    import cv2

    from adbench.raw_eval import binary_auroc_from_values

    detector, goods = _detector(args)
    scores: dict[bool, list[float]] = {False: [], True: []}
    for path in sorted((args.data / "test").glob("*/*.png")):
        score, _ = detector.predict(cv2.imread(str(path)))
        scores[path.parent.name != "good"].append(score)
    good, bad = sorted(scores[False]), scores[True]
    limits = {"zero": good[-1], "5pct": good[-1 - int(0.05 * len(good))]}
    return {
        "data": args.data.name,
        "precision": args.precision,
        "grid": detector.grid,
        "train_images": goods,
        "good_images": len(good),
        "bad_images": len(bad),
        "image_AUROC": binary_auroc_from_values(good + bad, [0] * len(good) + [1] * len(bad)),
        **{
            f"missed_at_{name}_false_alarm": sum(score <= limit for score in bad)
            for name, limit in limits.items()
        },
    }


def _bench(args: argparse.Namespace) -> dict:
    import cv2

    detector, goods = _detector(args)
    image = cv2.imread(str(next((args.data / "test").glob("*/*.png"))))
    totals, stages = [], []
    detector.predict(image)
    for _ in range(args.repeats):
        start = time.perf_counter()
        detector.predict(image)
        totals.append(time.perf_counter() - start)
        stages.append(dict(detector.timings))
    return {
        "input": image.shape[:2],
        "grid": detector.grid,
        "precision": args.precision,
        "train_images": goods,
        "seconds_median": round(statistics.median(totals), 3),
        "stages_median": {
            name: round(statistics.median(item[name] for item in stages), 3)
            for name in stages[0]
        },
        "note": "画像のデコードは含まない",
    }


def main() -> int:
    args = _parser().parse_args()
    if args.command == "export":
        import cv2

        from adbench.aligned_openvino import export_tile_model

        paths = sorted(glob.glob(args.calibration))
        if not paths:
            raise SystemExit("校正用の画像が見つかりません")
        chosen = random.Random(0).sample(paths, min(args.calibration_count, len(paths)))
        export_tile_model(args.models, [cv2.imread(path) for path in chosen])
        return 0
    result = _evaluate(args) if args.command == "eval" else _bench(args)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
