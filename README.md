# AlphaZero型AIの学習とゲーム複雑度の比較

Othello（4/6/8）、Kalah・マンカラ（4/6穴・各4石）、Connect Four（7×6）、Hex（4/6/8）の研究コードと保存済み実験結果です。seedは42・43・44を使用しています。

**このリポジトリは、別PCで保存結果を集計・グラフ化できるスナップショットです。** 学習済みモデルや自己対戦の全局面データは含めていません。公開時点の範囲とファイルのSHA-256は `snapshot_manifest.json` を参照してください。未完了の実験は未完了のまま収録しています。

2026年12月2日時点で、現行の9ゲーム条件×3 seedの全27実験に、飽和判定が得られた固定アンカー評価を収録しています。実験によって基準世代が異なります。研究ノート・論文章の原稿は [docs/research](docs/research)、作成済みの発表資料・図表は [docs/artifacts](docs/artifacts) にあります。下書きや発表資料には作成時点の暫定結果も含まれます。最新結果は `experiments/` の評価JSONを参照してください。

## 別PCで結果を見る

Python 3.10以上を用意して、次を実行します。

```sh
git clone https://github.com/hiro8-0215/game_gay.git
cd game_gay
python -m venv .venv
```

仮想環境を有効にします。

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```sh
# macOS / Linux
source .venv/bin/activate
```

表（JSON・CSV）だけなら、追加ライブラリは不要です。

```sh
python analyze_saved_results.py --summary-only
```

グラフも作る場合は、軽量な解析用ライブラリを入れます。GPU・CUDA・PyTorch・C++は不要です。

```sh
python -m pip install -r requirements-analysis.txt
python analyze_saved_results.py --all
```

出力先は `output/saved_analysis/` です。集計表 `summary.csv` / `summary.json`、保存済み対戦結果のグラフ、学習損失・所要時間の推移、同条件・同アンカーのseed比較グラフが生成されます。既存結果を書き換えたり、新たに対局・学習を行ったりしません。

条件を絞る例です。

```sh
# Connect Fourを全seed共通の第150世代アンカーで比較
python analyze_saved_results.py --game connect4 --anchor-generation 150

# Hex6・seed43/44だけを同じアンカー150で比較
python analyze_saved_results.py --game hex --size 6 --seed 43 44 --anchor-generation 150

# オセロ6・seed42の結果を表示
python analyze_saved_results.py --game othello --size 6 --seed 42
```

通常は各runの最新の完了済み主解析を選びます。`--all` は補助解析や途中結果も含め、保存された解析をすべて出力します。異なるアンカーや履歴間隔の結果は同じseed比較グラフに混ぜません。まだ実行していない条件に50%などの仮の値を補いません。

## VS Codeから実行する

このリポジトリのフォルダを開き、Python拡張機能で `.venv` のインタープリターを選択します。「実行とデバッグ」一覧の先頭に、次の項目があります。

- `解析: 保存JSONから全グラフ・集計（GPU不要）`
- `解析: ゲーム・seed指定（保存JSONのみ）`

起動設定は特定PCのPythonの絶対パスに依存せず、選択中のインタープリターを使います。既存の学習・モデル評価用設定も残してありますが、そちらの実行には後述の追加データ・環境が必要です。

## 収録したデータ

```text
experiments/<実験条件>/
  run_config.json                         実験条件・実行環境・元コードのハッシュ
  metrics.jsonl                           完了した世代の損失・時間・局面数
  metrics/iteration_*.json                 世代ごとのメトリクス（存在する場合）
  evaluations/latest_vs_history_*.json     勝敗数・先後別結果・スコア・信頼区間
  evaluations/*.csv                       保存済み集計
  *.png                                   保存済みグラフ
```

seed間最終モデル対戦や既存の複数条件集計も `experiments/` 以下に収録しています。`fixed-v3` などの旧条件はrun名とmanifestで区別してください。旧条件と現行条件を無条件に統合しないでください。

JSONにはアンカー世代、対戦相手世代、対局数、探索回数、勝敗・引き分け、先手/後手別の勝利、95%信頼区間などが記録されています。保存済みデータからの再集計は可能ですが、未対戦モデル間の勝敗をJSONだけから求めることはできません。

`run_config.json` は実験時点の監査情報として原文を保持しています。学習元PCの環境・ライブラリ・ネイティブ拡張のハッシュは公開コピーの解析環境と異なることがあります。これは結果を読むだけの解析には影響しません。稼働中に取得した `metrics.jsonl` は、完全に記録されたcommitted行までを収録します。

## 飽和判定の読み方

論文用に、全27実験の [自己対戦集計と検算手順](docs/research/paper_analysis_data.md) も収録しています。合法手数、方策エントロピー、局面の重複率を確認でき、保存済み対戦記録から飽和判定を再計算できます。

本研究での主な指標は、固定した最終/アンカーモデルと各過去モデルが拮抗し始める世代です。評価スコアは `勝ち=1、引き分け=0.5、負け=0`。同等性範囲45～55%に95%信頼区間全体が入り、それが5評価点連続したとき、最初の評価点を起点として保存します。4×4の毎世代補助解析と、通常の5世代刻みの解析は区別します。アンカー自身との対戦はこの起点判定から除外します。

この指標は基準モデルに対する相対的な同等性であり、理論上の最善手や絶対的な強さの証明ではありません。基準世代が異なる結果の起点をそのままseed差とみなさず、`anchor_generation`、`history_step`、ゲーム、プロトコル、対局数・探索回数を確認してください。

## 対戦・新しい検証をする場合

| 操作 | この公開コピーで可能か |
|---|---|
| 保存JSONの集計・グラフ再生成・学習時間の分析 | 可能。解析用ライブラリのみ |
| 同じPCで友達とクリック対戦 | 可能。`python play_trained_model_ui.py --friends`。NumPyとTkinterが必要 |
| 学習済みAIと対戦 | 対象モデルのcheckpointを追加すれば可能 |
| 未対戦の世代・seed同士を新しく評価 | 対象の全checkpointと推論/C++環境が必要 |
| 学習の途中再開 | この公開コピーだけでは不可。フル再開状態とリプレイが必要 |

学習済みAIを使う場合は、元PCから必要な `checkpoint_<世代>.pth.tar` を、同名の `experiments/<実験条件>/` に追加してください。`.gitignore` によりモデルや局面アーカイブは誤ってGitに追加されません。

元の `requirements.txt` は学習PCのCUDA 12.4 / PyTorch 2.5.1環境用です。保存結果を読むだけならインストールしないでください。新しいモデル対戦を行う場合のC++ビルド、モデルの整合性検査、学習環境の手順は [元の実行マニュアル](docs/README_ORIGINAL.md)、[MANUAL.md](MANUAL.md)、[FIXED_PROTOCOL.md](FIXED_PROTOCOL.md)、[CROSSGAME_PROTOCOL.md](CROSSGAME_PROTOCOL.md) を参照してください。OSやCPU/GPU構成を変えたモデル対戦は、元PCと同じ結果になる保証とは区別してください。

## コード・出典

学習・ゲームルール・C++探索のソースは元プロジェクトから収録し、保存済み結果の解析入口 `analyze_saved_results.py` と別PC向け起動設定を加えています。学習元のファイルは公開用コピーを作る際に変更しません。

元実装は [suragnair/alpha-zero-general](https://github.com/suragnair/alpha-zero-general) に由来します。[MIT LICENSE](LICENSE) の著作権表示を保持しています。研究設計・参考文献は [RESEARCH_PLAN_AND_PAPER_GUIDE.md](RESEARCH_PLAN_AND_PAPER_GUIDE.md)、[LITERATURE_REVIEW_AND_REFERENCES.md](LITERATURE_REVIEW_AND_REFERENCES.md) を参照してください。
