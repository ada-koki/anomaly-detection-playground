# DINOv2 の高解像度・CPU 検査

DINOv2 ViT-S/14（コード・重みとも Apache-2.0）のパッチ特徴を良品と比べる方式（AnomalyDINO と同系統）を、
GPU のない PC で 5M・12M 画素の画像に使うための実装です。結果は
[検証記録](verification/dinov2_highres.md) にまとめています。

## しくみ

1. **3 段階 Attention**（`adbench/pyramid_vit.py`）: 各パッチは、自分の窓（16×16 パッチ）は 1 つずつ、
   隣の 8 窓は 4×4 ごとの平均、それより遠い窓は窓ごとの平均を参照します。画像を切り分けて別々に
   推論するタイル方式と違い、どのパッチからも画像全体が見えます。
2. **縮小画像で当たりをつける**: 元の大きさと 448px の中間に縮小した画像を最後のブロックまで計算し、
   良品から遠い順に窓を 1 割選びます。
3. **選んだ窓だけを詳しく計算**（`adbench/pyramid_staged.py`）: 元の大きさの画像では、選んだ窓を全パッチで、
   ほかの窓を窓ごとの平均 1 つで計算します。粗い窓も参照するので、選んだ窓からは画像全体が見えます。
   ほかの窓は画素のまま先に平均するので、前処理とパッチの変換も選んだ窓の分だけで済みます。
   選ぶ数は固定なので、時間は画像の内容にほとんど左右されません。
4. **3 つの縮尺を平均**: 元の大きさ、中間、448px の異常マップを平均します。448px は通常の Attention で計算し、
   部品の入れ違いのような、広い範囲を見ないと分からない異常を受け持ちます。元の大きさと中間では、
   4・8・12 ブロック目の特徴を使います。
5. **int8 化**（`adbench/pyramid_openvino.py`）: OpenVINO と NNCF で量子化します。大きな入力で直接校正すると
   メモリが足りなくなるため、1120px で求めた量子化を大きいモデルへ移します。
6. **良品の代表点**: 良品の特徴は k-center で 5,000 点に絞ります。
7. **画像のスコア**: 異常度の高い面積 0.3% の平均と 1% の平均を、さらに平均します。小さな傷と大きな異常の
   両方に反応させるためです。

富士通の Spatial PHOTON の公開説明から「近くは詳細、遠くは集約」という考え方を参考にしていますが、
独自の実装で、PHOTON の再現ではありません。

## 使い方

```bash
python -m pip install --no-cache-dir -e ".[pyramid]"

# 入力サイズごとにモデルを作る。格子は 16 の倍数、画素数はその 14 倍
# 144 192 → 2016×2688（5M）、288 224 → 4032×3136（12M）、80 80 → 1120×1120
python scripts/run_pyramid.py export --grid 144 192 \
    --calibration 'datasets/MVTecAD/*/train/good/*.png' --models artifacts/g144x192

# 1 枚あたりの時間（画像の読み込みは含まない）
python scripts/run_pyramid.py bench --models artifacts/g144x192 --image sample.png --threads 4

# MVTec 形式のカテゴリで精度を測る
python scripts/run_pyramid.py eval --models artifacts/g80x80 \
    --dataset-root datasets/MVTecAD --category screw --output results/pyramid
```

選ばなかった窓をまとめる細かさは `export --cell` で変えられます（既定の 16 は窓ごとに 1 つ、4 なら 4×4 パッチごと）。
縮小画像の計算を減らしてさらに速くする方法は、[再学習した重みを使う](#再学習した重みを使う)にまとめています。

`export --keep 1` とすると、窓を選ばず全体を最後まで計算するモデルになります。`--no-scout` は縮小画像を使わず、
元の大きさの前半 `--split` ブロックで窓を選ぶモデル（以前の構成）を作ります。

Python から使う場合:

```python
from pathlib import Path
from adbench.pyramid_openvino import load_detector

detector = load_detector(Path("artifacts/g144x192"))
detector.fit([lambda p=p: cv2.imread(str(p)) for p in good_paths])  # 良品だけで登録
score, heatmap = detector.predict(cv2.imread("sample.png"))
```

`score` は良品の平均からの離れ具合（標準偏差の単位）です。合否のしきい値は、良品のスコアの分布を見て決めます。

## 再学習した重みを使う

縮小画像の計算（しくみの 2）は、後半の 8 ブロックで怪しい区画だけを細かく計算すると速くなります。
448px の結果と 4 ブロック目の特徴から良品との違いが大きい区画（4×4 パッチ）を 15% 選び、残りは区画ごとの平均 1 つで計算します。

元の DINOv2 は、粗い所と細かい所が混ざった入力を学習していません。そこで、混ざった入力でも元の DINOv2 と同じ特徴を
出すように、後半の 8 ブロックだけを再学習します。欠陥の画像やラベルは要りません。

```bash
# 4 コアの CPU で 40 分。--images を複数回指定すると、同じ割合で混ぜる
python scripts/train_mixed_vit.py --images 'photos/*.jpg' --images 'VisA/*/train/good/*.JPG' \
    --minutes 40 --output artifacts/mixed_vit.pt

python scripts/run_pyramid.py export --grid 144 192 --scout-weights artifacts/mixed_vit.pt \
    --calibration 'datasets/MVTecAD/*/train/good/*.png' --models artifacts/g144x192_mixed
```

`eval` と `bench` の使い方は変わりません。選ぶ割合は `export --scout-keep` で変えられます。`--scout-weights` を付けずに
`--scout-keep 0.15` だけを指定すると、元の DINOv2 の重みのまま同じ計算をします。

5M で 24%、12M で 11% 速くなります。MVTec AD の見逃しは、誤検出 5% では 34 件のまま変わらず、誤検出ゼロでは 75 件から 89 件に
増えました。欠陥の位置の精度（AUPRO）も 96.7 から 95.5 に下がります
（[検証記録](verification/dinov2_highres.md#再学習した重みを使う構成)）。精度を優先するときは、既定のモデルを使ってください。

重みは約 88MB あるため、リポジトリには入れていません。学習に使う画像のライセンスは用途に合うものを選んでください。

## 調節用のパラメータ

細かい傷が取れないワークのために、次の 3 つを登録後でも変えられます。モデルの変換や良品の登録のやり直しは要りません。
`detector.detail = 2` のように書き換えるか、`eval` と `bench` に `--detail 2` のように渡します。

| 名前 | 既定 | 意味 |
| --- | --- | --- |
| `detail` | 1 | 詳しく見る窓の数を、モデルを作ったときの割合の何倍にするか。大きいほど細かい傷を拾いやすく、遅くなる（縮小画像で窓を選ぶモデルだけ） |
| `score_area` | 0.003, 0.01 | スコアに使う、異常度の高い面積の割合（複数なら平均）。`(0.003,)` のように小さくするほど、小さな傷に敏感で、ごみにも反応しやすい |
| `fine_weight` | 1/3 | 元の大きさで見た結果の重み（0〜1）。残りは縮小した画像で等分する |

どれを変えてもスコアの大きさが変わるため、合否のしきい値は良品のスコアから決め直してください。

## 向きがそろわない部品

ネジのような細長い部品の向きがばらばらで、良品が少ないときは、`eval --align-band 0.4` で向きをそろえてから
検査できます（[検証記録](verification/dinov2_highres.md#向きをそろえる前処理)）。背景が一様で、
部品が 1 つだけ写り、両端の太さが違う画像を想定しています。Python では `adbench.alignment.align` を使います。

## 注意

- 良品の 5 枚に 1 枚は見本に入れず、見本 1 点ごとの「普段の距離」を測るために使います。印字や反射のように、
  良品でもばらつく見た目を異常と間違えにくくするためです。良品は 2 枚以上必要です。
- 入力の縦横比は、モデルの格子に合わせて変わります。撮像サイズに近い格子でモデルを作ってください。
- モデルの形式が変わったため、以前に作ったモデルは `export` で作り直してください。
- サーバー用 CPU の行列命令（AMX）を使うと、int8 の特徴が元のモデルからずれます。このため、環境変数
  `ONEDNN_MAX_CPU_ISA` が未設定なら、AMX を使わない `AVX512_CORE_VNNI` に設定します。同じプロセスでほかの
  OpenVINO のモデルを先に動かしていると効かないことがあるので、その場合は起動前に環境変数で指定してください。
- int8 の速さは VNNI 命令（AVX2-VNNI または AVX-512 VNNI）の有無で大きく変わります。
