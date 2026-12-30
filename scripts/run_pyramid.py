"""3 段階 Attention の DINOv2 検知器を、変換・評価・速度計測する。

例::

    python scripts/run_pyramid.py export --grid 80 80 --calibration 'datasets/MVTecAD/*/train/good/*.png' --models artifacts/g80
    python scripts/run_pyramid.py eval --models artifacts/g80 --dataset-root datasets/MVTecAD --category screw --output results/pyramid
    python scripts/run_pyramid.py bench --models artifacts/g144x192 --image sample.png
"""

from __future__ import annotations

import argparse
import csv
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
    export.add_argument("--grid", type=int, nargs=2, required=True, metavar=("H", "W"),
                        help="パッチ格子（16 の倍数）。画素数は 14 倍")
    export.add_argument("--keep", type=float, default=0.1,
                        help="詳しく計算する窓の割合。1 なら全窓")
    export.add_argument("--cell", type=int, choices=(4, 8, 16), default=16,
                        help="選ばなかった窓をまとめる区画の一辺（パッチ数）")
    export.add_argument("--scout-keep", type=float, default=1.0,
                        help="縮小画像で計算する窓の割合。1 なら全部計算する")
    export.add_argument("--no-scout", action="store_true",
                        help="縮小画像を使わず、元の大きさの前半ブロックで窓を選ぶ")
    export.add_argument("--split", type=int, default=4, 
                        help="--no-scout のとき、窓を選ぶ前に全窓で計算するブロック数")
    export.add_argument("--calibration", required=True, help="校正用の良品画像の glob")
    export.add_argument("--calibration-count", type=int, default=30)
    evaluate = commands.add_parser("eval", help="MVTec 形式のカテゴリで精度を測る")
    evaluate.add_argument("--dataset-root", type=Path, required=True)
    evaluate.add_argument("--category", required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--train-limit", type=int, default=0,
                          help="登録に使う良品の枚数（乱数 0 で選ぶ）。0 なら全部")
    evaluate.add_argument("--align-band", type=float, default=0,
                          help="細長い部品の向きをそろえ、中央のこの割合の高さだけを検査する（0 なら無効）")
    evaluate.add_argument("--product-masks", type=Path,
                          help="製品の範囲を白く塗ったマスクのフォルダ（train/good の画像と同じ名前の PNG、"
                               "5 枚が目安）。背景を色で見分けられない品種だけで使う")
    evaluate.add_argument("--map-size", type=int, default=448)
    bench = commands.add_parser("bench", help="1枚あたりの処理時間を測る")
    bench.add_argument("--image", type=Path, required=True, help="入力サイズへ拡大して使う")
    bench.add_argument("--repeats", type=int, default=5)
    for command in (export, evaluate, bench):
        command.add_argument("--models", type=Path, required=True)
    for command in (evaluate, bench):
        command.add_argument("--precision", choices=("int8", "f32"), default="int8")
        command.add_argument("--threads", type=int, default=0)
        command.add_argument("--bank-size", type=int, default=5000)
        command.add_argument("--detail", type=int, default=1,
                             help="詳しく見る窓の数を何倍にするか。大きいほど細かい傷に強く、遅い")
        command.add_argument("--score-area", type=float, nargs="+", default=[0.003, 0.01],
                             help="スコアに使う面積の割合（複数可）。小さいほど小さな傷に敏感")
        command.add_argument("--fine-weight", type=float,
                             help="細かく見た結果の重み（0〜1）。省くとモデルの既定値")
        command.add_argument("--product-only", action=argparse.BooleanOptionalAction, default=True,
                             help="製品の領域だけで採点する（背景を見分けられる品種だけ）")
    return parser


TUNING = ("detail", "score_area", "fine_weight", "product_only")


def _tuning(args: argparse.Namespace) -> dict:
    return {name: getattr(args, name) for name in TUNING if getattr(args, name) is not None}


def _evaluate(args: argparse.Namespace) -> dict:
    import cv2
    import numpy as np

    from adbench.paper_metrics import pixel_metrics, ranking_metrics
    from adbench.pyramid_openvino import load_detector
    from adbench.raw_eval import binary_auroc_from_values, pixel_auroc_from_arrays

    root = args.dataset_root / args.category
    detector = load_detector(args.models, args.precision, args.bank_size, args.threads, **_tuning(args))
    train = sorted((root / "train" / "good").glob("*.png"))
    if args.train_limit:
        train = random.Random(0).sample(train, min(args.train_limit, len(train)))
    start = time.perf_counter()
    if args.align_band:
        from adbench.alignment import align, restore_map

        def load(path: Path):
            return align(cv2.imread(str(path)), args.align_band)[0]
    else:

        def load(path: Path):
            return cv2.imread(str(path))

    marked = []
    if args.product_masks:
        if args.align_band:
            raise SystemExit("--product-masks と --align-band は同時に使えません")
        for path in sorted(args.product_masks.glob("*.png")):
            image = cv2.imread(str(root / "train" / "good" / path.name))
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                raise SystemExit(f"良品の画像かマスクを読めません: {path.name}")
            marked.append((image, mask))
        if not marked:
            raise SystemExit("--product-masks のフォルダに PNG がありません")
    detector.fit([lambda path=path: load(path) for path in train], marked=marked)
    fit_seconds = time.perf_counter() - start

    size = args.map_size
    names, scores, labels, maps, masks = [], [], [], [], []
    for path in sorted((root / "test").glob("*/*.png")):
        kind = path.parent.name
        if args.align_band:
            image = cv2.imread(str(path))
            band, matrix = align(image, args.align_band)
            score, band_map = detector.predict(band)
            grid_map = restore_map(band_map, matrix, band.shape[:2], image.shape[:2])
        else:
            score, grid_map = detector.predict(load(path))
        full = cv2.resize(grid_map, (size, size), interpolation=cv2.INTER_LINEAR)
        maps.append(cv2.GaussianBlur(full, (0, 0), 4.0 * size / 448).reshape(-1))
        names.append(f"{kind}/{path.name}")
        scores.append(score)
        labels.append(int(kind != "good"))
        if kind == "good":
            masks.append(np.zeros((size, size), dtype=np.uint8))
        else:
            mask = cv2.imread(
                str(root / "ground_truth" / kind / f"{path.stem}_mask.png"),
                cv2.IMREAD_GRAYSCALE,
            )
            resized = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
            masks.append((resized > 0).astype(np.uint8))
    flat = np.concatenate(maps)
    image = ranking_metrics(scores, labels)
    pixel = pixel_metrics(flat, masks)
    result = {
        "category": args.category,
        "precision": args.precision,
        "models": args.models.name,
        "bank_size": args.bank_size,
        **_tuning(args),
        "product_region": type(detector.region).__name__ if detector.region else None,
        "train_images": len(train),
        "test_images": len(labels),
        "image_AUROC": binary_auroc_from_values(scores, labels),
        "image_AP": image["ap"],
        "image_F1max": image["f1max"],
        "pixel_AUROC": pixel_auroc_from_arrays(flat, np.concatenate([m.reshape(-1) for m in masks])),
        "pixel_AP": pixel["ap"],
        "pixel_F1max": pixel["f1max"],
        "pixel_AUPRO": pixel["aupro"],
        "fit_seconds": round(fit_seconds, 1),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.category}_scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "is_defect", "score"])
        writer.writerows(zip(names, labels, (f"{score:.6f}" for score in scores), strict=True))
    path = args.output / f"{args.category}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _bench(args: argparse.Namespace) -> dict:
    import cv2
    import numpy as np

    from adbench.pyramid_openvino import PATCH, load_detector

    detector = load_detector(args.models, args.precision, args.bank_size, args.threads, **_tuning(args))
    rows, cols = detector.grids["fine"]
    image = cv2.resize(cv2.imread(str(args.image)), (cols * PATCH, rows * PATCH))
    rng = np.random.default_rng(0)

    def variant():
        noise = rng.integers(-3, 4, image.shape, dtype=np.int16)
        return np.clip(image + noise, 0, 255).astype(np.uint8)

    detector.fit([variant] * 3, per_image=args.bank_size)
    detector.predict(image)
    totals, stages = [], []
    for _ in range(args.repeats):
        start = time.perf_counter()
        detector.predict(image)
        totals.append(time.perf_counter() - start)
        stages.append(dict(detector.timings))
    return {
        "models": args.models.name,
        "precision": args.precision,
        "input": [rows * PATCH, cols * PATCH],
        "threads": args.threads,
        "bank_size": args.bank_size,
        **_tuning(args),
        "seconds_median": round(statistics.median(totals), 3),
        "seconds_max": round(max(totals), 3),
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

        from adbench.pyramid_openvino import export_models

        paths = sorted(glob.glob(args.calibration))
        if not paths:
            raise SystemExit("校正用の画像が見つかりません")
        chosen = random.Random(0).sample(paths, min(args.calibration_count, len(paths)))
        export_models(
            args.models,
            tuple(args.grid),
            [cv2.imread(path) for path in chosen],
            keep=args.keep,
            split=args.split,
            scout=not args.no_scout,
            cell=args.cell,
            scout_keep=args.scout_keep,
        )
        return 0
    result = _evaluate(args) if args.command == "eval" else _bench(args)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
