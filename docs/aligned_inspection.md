# 位置をそろえた製品の検査（DINOv2、CPU）

撮った画像の位置と向きをそろえられる製品のために、良品の**同じ場所とだけ**比べる方式です。
[高解像度・CPU 検査](dinov2_highres.md)（以下、通常の構成）と違い、良品のほかの場所とは比べません。
結果は[検証記録](verification/aligned_inspection.md)にまとめています。

## どちらを使うか

| 製品 | 使う方式 |
| --- | --- |
| 基板のように、模様の位置が毎回同じ | この方式 |
| 向きがばらばら、転がって印字の位置が変わる、斑点の位置が 1 個ごとに違う、形が 1 個ごとに違う | 通常の構成 |

条件に合わない製品に使うと、見逃しが大きく増えます。位置のずれは数画素以内にそろえてください。

## しくみ

1. 画像を約 1.3 倍に拡大し、448px のマスに切ります。
2. マスごとに DINOv2 ViT-S/14 の 4 ブロック目までを計算します。残りのブロックは計算しません。
3. パッチごとに、すべての良品の同じ場所と、その周り 1 パッチのうち、最も近いものとの距離を求めます。
4. 場所ごとの上限を引きます。上限は、良品を 1 枚ずつ残りの良品と比べたときの最大の距離です。
   もともとばらつく場所では高く、ばらつかない場所では低くなります。
5. 値の大きい所を元の画像の 2,000 画素分と 6,000 画素分だけ取り、それぞれの平均をさらに平均してスコアにします。

## 使い方

```bash
python -m pip install --no-cache-dir -e ".[pyramid]"

# モデルを作る（画像の大きさによらず 1 回だけ）
python scripts/run_aligned.py export \
    --calibration 'datasets/MVTecAD/*/train/good/*.png' --models artifacts/aligned

# 位置をそろえて切り出した画像（train/good・test/good・test/不良名）で見逃しを測る
python scripts/run_aligned.py eval --models artifacts/aligned --data roi/board --mask roi/board/mask.png
```

Python からは、`load_detector` の `for_aligned` だけで切り替えられます。既定は `False`（通常の構成）です。

```python
from pathlib import Path
from adbench.pyramid_openvino import load_detector

detector = load_detector(Path("artifacts/g144x192"), for_aligned=True)
detector.fit([lambda p=p: cv2.imread(str(p)) for p in good_paths])
score, heatmap = detector.predict(cv2.imread("sample.png"))
```

`scripts/run_pyramid.py export` は、両方の方式のモデルを同じフォルダに作ります。以前に作ったフォルダには、
上の `run_aligned.py export` で `--models` に同じフォルダを指定すると追加できます。
検査する範囲を絞るときは、`for_aligned=True` と一緒に `mask=mask` も渡します。

方式を変えると、スコアの大きさも変わります。登録し直して、しきい値も決め直してください。
合否のしきい値は、登録に使っていない良品のスコアから決めてください。

## 調節用のパラメータ

| 名前 | 既定 | 意味 |
| --- | --- | --- |
| `score_pixels` | 2000, 6000 | スコアに使う面積（元の画像の画素数）。小さくすると小さな欠けに敏感になり、ごみにも反応しやすい |
| `mask` | なし | 検査する所を 0 以外にした画像。背景や、光り方が 1 個ごとに違う縁を外す |
| `zoom` | 1.3 | 画像を何倍に拡大して見るか。448px のマスで割り切れる、いちばん近い大きさになる。変えたら登録し直す |
| `reach` | 1 | 同じ場所から何パッチ離れた所まで比べるか。1 パッチは元の画像の `14 / zoom` 画素（既定で約 11 画素）。変えたら登録し直す |
| `precision` | int8 | `int8`・`f32`・`bf16`。`bf16` は対応する CPU だけで使える |

どれを変えても、しきい値は良品から決め直してください。

## 注意

- **良品は多いほどよく、別の個体を集めてください。** 検証では 60 枚を 30 枚に減らすと見逃しが約 2 倍に
  増えました。同じ 1 個を何枚も撮った画像では、ばらつきを小さく見積もってしまいます。
- 良品の特徴をすべて持つため、良品の枚数と画像の大きさに比例してメモリを使います。
- 位置合わせの処理は含みません。登録と検査で同じ大きさの画像を渡してください。
- `int8` では AMX を使わない設定にします。同じプロセスで `bf16` と混ぜると、`bf16` も AMX を使えず遅くなります。
