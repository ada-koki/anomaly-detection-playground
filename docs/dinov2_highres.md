# DINOv2 の高解像度・CPU 検査

DINOv2 ViT-S/14（コード・重みとも Apache-2.0）のパッチ特徴を良品と比べる方式（AnomalyDINO と同系統）を、
GPU のない PC で 5M・12M 画素の画像に使うための実装です。結果は
[検証記録](verification/dinov2_highres.md) にまとめています。

## しくみ

1. **3 段階 Attention**（`adbench/pyramid_vit.py`）: 各パッチは、自分の窓（16×16 パッチ）は 1 つずつ、
   隣の 8 窓は 4×4 ごとの平均、それより遠い窓は窓ごとの平均を参照します。画像を切り分けて別々に
   推論するタイル方式と違い、どのパッチからも画像全体が見えます。
2. **2 段構え**（`adbench/pyramid_staged.py`）: 4 ブロック目までは全体を計算し、良品から遠い順に窓を
   4 割選びます。残りの 8 ブロックでは、選んだ窓だけを全パッチで計算し、ほかの窓は粗い文脈として残します。
   選ぶ数は固定なので、時間は画像の内容にほとんど左右されません。
3. **全体画像の併用**: 448px に縮小した画像も通常の Attention で計算し、両方の異常マップを平均します。
   部品の入れ違いのような、広い範囲を見ないと分からない異常のためです。
4. **int8 化**（`adbench/pyramid_openvino.py`）: OpenVINO と NNCF で量子化します。大きな入力で直接校正すると
   メモリが足りなくなるため、1120px で求めた量子化を大きいモデルへ移します。
5. **良品の代表点**: 良品の特徴は k-center で 5,000 点に絞ります。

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

`export --keep 1` とすると、窓を選ばず全体を最後まで計算するモデルになります。

Python から使う場合:

```python
from pathlib import Path
from adbench.pyramid_openvino import load_detector

detector = load_detector(Path("artifacts/g144x192"))
detector.fit([lambda p=p: cv2.imread(str(p)) for p in good_paths])  # 良品だけで登録
score, heatmap = detector.predict(cv2.imread("sample.png"))
```

`score` は良品の平均からの離れ具合（標準偏差の単位）です。合否のしきい値は、良品のスコアの分布を見て決めます。

## 調節用のパラメータ

細かい傷が取れないワークのために、次の 3 つを登録後でも変えられます。モデルの変換や良品の登録のやり直しは要りません。
`detector.detail = 2` のように書き換えるか、`eval` と `bench` に `--detail 2` のように渡します。

| 名前 | 既定 | 意味 |
| --- | --- | --- |
| `detail` | 1 | 詳しく見る窓の数を、モデルを作ったときの割合の何倍にするか。大きいほど細かい傷を拾いやすく、遅くなる（縮小画像で窓を選ぶモデルだけ） |
| `score_area` | 0.01 | スコアに使う、異常度の高い面積の割合。小さいほど小さな傷に敏感で、ごみにも反応しやすい |
| `fine_weight` | 0.5 | 元の大きさで見た結果の重み（0〜1）。残りは全体画像の重み |

どれを変えてもスコアの大きさが変わるため、合否のしきい値は良品のスコアから決め直してください。

## 注意

- 良品の 5 枚に 1 枚は見本に入れず、見本 1 点ごとの「普段の距離」を測るために使います。印字や反射のように、
  良品でもばらつく見た目を異常と間違えにくくするためです。良品は 2 枚以上必要です。
- 入力の縦横比は、モデルの格子に合わせて変わります。撮像サイズに近い格子でモデルを作ってください。
- int8 の速さは VNNI 命令（AVX2-VNNI または AVX-512 VNNI）の有無で大きく変わります。
