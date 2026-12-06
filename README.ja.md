# サッカー映像のトラッキングとピッチの2D化

[![CI](https://github.com/w4ter-fox/soccer-tracking/actions/workflows/ci.yml/badge.svg)](https://github.com/w4ter-fox/soccer-tracking/actions/workflows/ci.yml)

スマホで撮ったサッカーの試合映像から、選手・審判・ボールを追跡し、ピッチの位置合わせをして全選手を実寸（メートル）の2Dピッチに配置する。カメラがセンターサークルからゴール前へパンする映像でも、手動の点取りなしで位置合わせできる。

<p align="center">
  <img src="docs/media/demo.gif" alt="元動画（左）とトラッキング結果（右）" width="100%">
</p>

<p align="center">
  <img src="docs/media/demo_registration.gif" alt="推定したホモグラフィで投影したピッチの白線（マゼンタ）と芝の縞の境界（水色）" width="49%">
  <img src="docs/media/demo_2d.gif" alt="2Dピッチへの配置" width="49%">
</p>

<p align="center"><sub>左：推定したホモグラフィで投影したピッチの白線（マゼンタ）と芝の縞の境界（水色）。右：実寸の2Dピッチへの配置。</sub></p>

## 特徴

- **隠れても途切れにくい追跡**：YOLO11 + ByteTrack に加えて、途切れたトラックを「最後の速度でそのまま進んだ位置」から探してつなぎ直す（ハンガリアン法、チームの制約つき）。
- **チームはトラック単位で決める**：ユニフォームの色をトラック全体で集計（他の選手と重なったフレームは除外）するので、途中で色が変わらない。
- **ボールは経路として選ぶ**：全体・タイル分割・予測位置の切り出しの3通りの推論で候補を集め、動的計画法で最ももっともらしい軌道を選び、2次式（弾道）で欠けを埋める。ペナルティマークとセンターマークの誤検出はピッチ座標で除外する。
- **手動の点取りなしの位置合わせ**：SoccerNet-Calibration でフルスクラッチ学習した軽量 U-Net（MobileNetV3 + Coordinate Attention、4.07M パラメータ）で37個の目印を数フレームごとに検出し、間のフレームはカメラの動き（ORB）でつなぎ、白線と芝の縞で補正する。

## 結果

| 項目 | 指標 | 値 |
|---|---|---|
| キーポイント検出（SoccerNet-Calibration 検証用 1,629 枚） | PCK@5px（入力 640×352） | 0.891 |
| | ホモグラフィを作れる画像の割合（正しい点が5点以上） | 95.1% |
| | 画面外の目印を誤って検出した割合 | 0.3% |
| 位置合わせ（合成映像、センターサークルからゴール前へのパン、300 フレーム） | 地面上の誤差の中央値 | 0.17 m |
| トラックのつなぎ直し（合成、0.3〜2 秒の途切れ 17 箇所） | 正しいつなぎ / 誤ったつなぎ | 16 / 0 |

### 処理速度

RTX 3080 で精度を優先した既定の設定のとき、630 フレーム（実時間 9.4 秒）のデモ映像の処理に、位置合わせを含めて約 190 秒、位置合わせの結果を再利用すると約 100 秒かかる（記録にある高速化の前）。試合後の分析向けで、リアルタイム用ではない。時間の半分以上は YOLO11x の推論で、学習したキーポイントの U-Net は 1 回 11.7 ms、位置合わせの時間の約 2%。段階ごとの内訳と高速化の記録は [docs/performance.ja.md](docs/performance.ja.md) にある。

## セットアップ

```bash
sudo apt install -y ffmpeg
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"
```

動作確認した環境：Ubuntu 26.04（WSL2）/ Python 3.12 / PyTorch 2.14（CUDA 13.0）/ RTX 3080。

動画は `data/` に置く（Windows 側の `/mnt/c` から直接読むと遅いので、Linux 側にコピーする）。

## 使い方

```bash
uv run soccer-track video3.mov --slowdown 4 --kp-model models/pitch_kp/best.pt
uv run soccer-visualize video3.mov
```

| 出力（`data/`） | 内容 |
|---|---|
| `<名前>_tracking.mp4` | チーム・審判・GK で色分けした箱とボールの軌跡を重ねた動画 |
| `<名前>_positions.csv` | フレームごとの位置（画像座標とピッチ座標[m]） |
| `<名前>_tracks.csv` | トラックごとのチームと、その決まり方 |
| `<名前>_homography.npz` | フレームごとの 画像→ピッチ のホモグラフィ |
| `<名前>_2d.mp4` | 2Dピッチ上の選手の動き |

- `--slowdown 4`：入力が 4 倍のスローの場合（iPhone のスロー撮影など）。時間に関する設定を実時間に合わせる。
- `src/soccer_tracking/config.py`：調整できる値（`Config`）とユニフォームの色（`DEFAULT_JERSEY_COLORS`）。
- 位置合わせの確認：`uv run soccer-register video3.mov --kp-model models/pitch_kp/best.pt --debug-video` で、投影したピッチの白線を重ねた `<名前>_registration.mp4` が出る。
- モデルがない場合は `uv run soccer-keyframes video3.mov` で数フレームの目印を手でクリックする。

## キーポイント検出モデルの学習

```bash
uv run --with SoccerNet python -c "from SoccerNet.Downloader import SoccerNetDownloader as D; D(LocalDirectory='$HOME/data/soccernet').downloadDataTask(task='calibration-2023', split=['train','valid','test'])"
uv run python -m soccer_tracking.kp.convert_soccernet --soccernet ~/data/soccernet/calibration-2023 --out ~/data/sn_keypoints
uv run python -m soccer_tracking.kp.train --data ~/data/sn_keypoints --out models/pitch_kp --workers 4
```

SoccerNet-Calibration の注釈は白線上の点で、キーポイントそのものはない。`kp/convert_soccernet.py` は、白線の交点と白線そのものの対応から画像ごとにホモグラフィを求め（正規化 DLT）、交点が少ないセンター付近の画角ではサークルの中心と左右端を幾何学的に求め、全注釈点に当てはめ直してから37個の目印を投影する。メインカメラ以外の画角など、約半数の画像は除外される。

自分の映像で追加学習するときは、`soccer_tracking.kp.annotate` で位置合わせの結果を初期値にして点を直し、`soccer_tracking.kp.train --extra ... --init ...` で混ぜて学習する。

## 構成

```
src/soccer_tracking/
├── track.py          全体の流れ：検出 → 追跡 → つなぎ直し → チーム → ボール → 出力（コマンド: soccer-track）
├── registration.py   全フレームの位置合わせ（コマンド: soccer-register）
├── visualize.py      2Dピッチの描画（コマンド: soccer-visualize）
├── keyframes.py      手動のキーフレーム指定、任意（コマンド: soccer-keyframes）
├── config.py         調整できる値とクラスID
├── ball.py           ボールの候補、動的計画法による経路選択、弾道フィット
├── linking.py        速度の外挿による途切れたトラックのつなぎ直し
├── teams.py          トラック単位のチームの決定
├── jersey.py         ユニフォームの色の判定
├── vision.py         ピッチの領域、白線、カメラの動き、カット検出
├── video_io.py       フレーム番号を正確にそろえる読み込みと H.264 の書き出し
├── pitch.py          ピッチのモデル（メートル座標、目印と白線）
└── kp/               ピッチのキーポイント検出（変換・モデル・データ・学習・推論・アノテーション）
tests/                pytest のテスト（CPU だけで動き、GitHub Actions で実行）
scripts/make_demo.py  README の GIF（docs/media）を作る
scripts/profile_track.py  soccer-track の段階ごとの処理時間を計測する
scripts/profile_registration.py  soccer-register の段階ごとの処理時間を計測する
```

## 開発

```bash
uv sync --group dev
uv run pytest
uv run ruff check src tests scripts
```

テストは合成データ（描画したピッチの白線、走る選手とボールの軌道のシミュレーション、SoccerNet 形式の注釈）を使うので、GPU や動画なしで動く。

## 制約

- リアルタイム処理ではない。トラックのつなぎ直しとボールの経路選択は映像全体を読んでから行う（速度は「処理速度」を参照）。
- ボールは2Dに出さない。地面の平面へのホモグラフィでは浮いたボールの位置が出せず、映っていない区間も再現できないため。ボールはトラッキング動画で見る。
- ユニフォームの色は試合ごとに HSV の範囲で設定する。
- 選手の名前との対応付けはまだない（トラック ID は匿名）。
- スマホのスロー動画（.mov）は可変フレームレートなので、CSV の `time_s` は近似値。

## 謝辞

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)、[supervision](https://github.com/roboflow/supervision)、[trackers](https://github.com/roboflow/trackers)、[mplsoccer](https://github.com/andrewRowlinson/mplsoccer)、[SoccerNet](https://www.soccer-net.org/) の Camera Calibration データセットを使用した。SoccerNet で学習した重みはこのリポジトリでは配布しない（共有する場合は SoccerNet の利用条件を確認すること）。

このプロジェクトは、コードの生成・デバッグ・ドキュメントの作成に Claude（Anthropic）の支援を受けて開発した。設計上の判断、実映像での実験、モデルの学習は作者が行った。