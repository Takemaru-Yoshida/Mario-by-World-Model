# World-Model Agent for Super Mario Bros 1-1

DreamerV3 系の世界モデルエージェントで、Super Mario Bros の World 1-1 をピクセル入力のみからクリアします。
このリポジトリには**最新モデル（`v19_cons2`）の学習済み重みと、その学習・評価に必要なコードだけ**を収録しています。

<p align="center"><img src="assets/training_progress.png" width="720"></p>

クリア動画（決定論的方策、266 step）: [`assets/clear_deterministic.mp4`](assets/clear_deterministic.mp4)

評価動画は下の表と同じ 50 エピソード分すべてを収録しています（ファイル名は `ep番号_x到達位置[_FLAG].mp4`）。
- [`assets/videos/deterministic/`](assets/videos/deterministic/): 決定論的方策、50 本（すべてクリア）
- [`assets/videos/sampling/`](assets/videos/sampling/): 方策からサンプリング、50 本（失敗 4 本: `ep13_x2471`、`ep40_x1786`、`ep42_x809`、`ep45_x809`）

## 結果

同じ 50 エピソード（評価シード 100、ε = 0、CPU）での成績です。

| 行動の選び方 | クリア率 | クリアまでの平均 step |
|---|---|---|
| **決定論的（argmax、推奨）** | **50/50** | **266.1**（49 回が 266 step） |
| 方策からサンプリング | 46/50 | 268.4 |

サンプリング時の失敗は、方策が迷っている数少ない場面（ジャンプの踏み切り、敵への接近）で確率の低い行動を引いたことが原因です。方策の最頻値はすべてのエピソードでクリアします。実行時は `--deterministic` を推奨します。

1 step = 4 フレーム（frame skip 4）。1 回の試行は単一シードの学習経路の結果です。

## モデル構成

```
NES フレーム (240×256 RGB)
  └─ グレースケール → HUD（上 32 行）を除去 → 64×64 に縮小 → [-0.5, 0.5]
       │
       ▼
 CNN Encoder ── Conv(4×4, stride 2) ×4, ch 32→64→128→256, ReLU → e_t (1024 次元)
       │
       ▼
 RSSM（Recurrent State-Space Model）
   h_t = GRU( Linear[z_{t-1} ⊕ a_{t-1}], h_{t-1} )          決定論的状態 512 次元
   prior     p(z_t | h_t)        ┐ z: 32 変数 × 32 クラスのカテゴリカル
   posterior q(z_t | h_t, e_t)   ┘ （straight-through サンプル、1% unimix）
   特徴量 s_t = [h_t, z_t]  (512 + 1024 = 1536 次元)
       │
       ├─ 表現学習: NEPA（次埋め込み予測）
       ├─ ヘッド群: reward / continue / hazard / object
       └─ Actor-Critic（想像上のロールアウトで学習）
```

### 1. 観測の前処理（`wm_agent/env_wrappers.py`）
- `SuperMarioBros-1-1-v0`、行動空間は `SIMPLE_MOVEMENT`（7 行動）、frame skip 4。
- スコアとタイマーの帯（上 32 行）は毎 step 変化するだけでダイナミクスの情報がないため、縮小前に切り落とします。
- 方策が受け取るのはこの 64×64 グレースケール画像だけです。

### 2. 世界モデル（`wm_agent/models.py`, `wm_agent/agent.py`）
| 構成要素 | 内容 |
|---|---|
| CNN Encoder | 4 層の畳み込み（kernel 4, stride 2）、出力 1024 次元 |
| RSSM | GRUCell 512 次元＋カテゴリカル潜在変数 32×32。prior と posterior はそれぞれ MLP（512 units, LayerNorm, SiLU） |
| KL 損失 | DreamerV3 方式の 2 項（dynamics 0.5 ／ representation 0.1）、free bits 1.0（合計 KL に対して） |
| 学習時の入力の揃え方 | `(o_t, a_{t-1}, r_{t-1}, done_t)`。エピソードをまたぐ窓は `is_first` で RSSM 状態をリセット |

### 3. 表現学習: NEPA（`wm_agent/repr_jepa.py`）
画素再構成の代わりに、**埋め込み空間での多段予測**で潜在表現を学習します。
- ターゲット: エンコーダと射影層（256 次元）の EMA コピー（τ = 0.01、勾配は流さない）が出す埋め込み ē。
- 各 posterior 状態から、実際に取った行動で RSSM の prior を K = 3 step 展開し、ē_{t+1..t+3} を予測します（損失は 2 − 2cos、重み 2.0）。
- 表現の崩壊を防ぐため、VICReg 型の分散ヒンジを併用します。
- 補助デコーダは勾配を切った特徴量だけから学習するので、表現には影響しません。夢（dream）動画の可視化にだけ使います。

### 4. 予測ヘッド（いずれも MLP 2 層 × 512 units）
| ヘッド | 出力 | 役割 |
|---|---|---|
| reward | two-hot（255 ビン、symlog 空間） | 報酬の予測 |
| continue | ベルヌーイ | エピソードが続くかどうか |
| hazard | ベルヌーイ | 「8 step 以内に死ぬか」。敵の接近を潜在表現に書き込ませる補助課題（重み 2.0） |
| object | 16 次元の回帰 | NES の RAM から取った特権的な教師信号（マリオの高さ、敵 5 体それぞれの有無・dx・dy）。**学習時の補助損失にだけ使い、方策の入力にはしません** |

**Open-loop 教師（overshooting、`wm_agent/aux_losses.py`）**: 4 つのヘッドは posterior の特徴量に加えて、prior を 3 step 展開した特徴量でも学習します。Actor が想像で使うのは prior の特徴量なので、想像の中での報酬・死亡・敵位置の予測精度を直接上げることになります。

### 5. Actor-Critic（想像上のロールアウト）
- posterior 状態を起点に prior で 15 step を想像し、λ-return（γ = 0.99, λ = 0.95）で学習します。
- Actor: MLP → 7 行動のロジット（1% unimix、エントロピー係数 3e-4）。
- Critic: two-hot 分布（255 ビン）。EMA ターゲット critic（τ = 0.02）への slow regularizer と、リターンのパーセンタイル正規化を使います。

### 6. 報酬設計
| 項 | 値 |
|---|---|
| 進行報酬（毎 step） | `max(raw, −15) / 12`（raw = 4 フレーム分の Δx＋時間＋死亡の gym 報酬）。走る（12 px/step）と 1.0、歩く（7 px/step）と 0.58 |
| ゴール | +10 |
| 死亡 | −3（追加ペナルティ） |
| 時間コスト | 毎 step −0.03 |

### 7. 学習の仕組み
- CPU のコレクタープロセスがゲームをプレイし、その間に MPS（または CUDA/CPU）のトレーナーが更新します。train-ratio ゲート（最大 32 リプレイ step / 環境 step）で両者の釣り合いを取ります。
- リプレイバッファ 600k step、バッチ 16 × 系列長 64。
- Adam（世界モデル 1e-4、actor/critic 3e-5）、Adaptive Gradient Clipping 0.3。
- 全ハイパーパラメータは `wm_agent/config.py` の `DreamerConfig` とプリセット（`v12`〜`v19`）にまとまっています。チェックポイントにも学習時の設定がそのまま保存されています。

### 学習の経路（合計 約 2.2M 環境 step）
| 段階 | プリセット / 変更点 | 追加 step |
|---|---|---|
| v17 | v14 の世界モデル（HUD 除去＋NEPA＋object head＋overshooting）＋線形の進行報酬。ゼロから学習 | 400k |
| v17 継続 ×2 | 同上 | +800k |
| v19 | ＋時間コスト 0.03、ε-z-greedy 探索（ランダム行動を 4〜8 step 繰り返す） | +400k |
| v19_cons | ε = 0 で定着 | +200k |
| **v19_cons2（本モデル）** | ε = 0 で継続（seed 47） | +400k |

## 使い方

```bash
python3.9 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 評価（動画は videos/ に保存）
python evaluate_dreamer.py --checkpoint checkpoints/agent_final.pt --episodes 20 --deterministic

# 世界モデルの「夢」（実画像と想像の並置動画）
python dream_dreamer.py --checkpoint checkpoints/agent_final.pt --episodes 3 --horizon 60

# 本モデルから学習を続ける
python train_dreamer.py --preset v19 --resume checkpoints/agent_final.pt \
    --set epsilon_start=0.0 --total_env_steps 400000 --save_dir outputs_continue

# ゼロから学習（既定は v17 プリセット）
python train_dreamer.py --preset v17 --total_env_steps 400000

# テスト
python -m pytest -q
```

## ファイル構成

```
wm_agent/
  config.py          ハイパーパラメータとプリセット
  models.py          CNN Encoder/Decoder, MLP, RSSM, TwoHot
  agent.py           DreamerV3Agent（世界モデル・Actor-Critic の学習、推論、保存）
  repr_jepa.py       JEPA / NEPA 表現学習
  repr_vae.py        画素再構成（v12 以前の方式）
  representation.py  表現学習の共通インターフェース
  aux_losses.py      object 損失と open-loop（overshooting）損失
  env_wrappers.py    Mario 環境、前処理、報酬設計、RAM 特徴量
  replay.py          エピソードをまたぐ窓を作るリプレイバッファ
  collector.py       非同期コレクタープロセス
  training_utils.py  ログ、評価、プロット
train_dreamer.py     学習
evaluate_dreamer.py  評価・動画保存
dream_dreamer.py     世界モデルの想像の可視化
checkpoints/agent_final.pt  最新モデル（v19_cons2、約 72 MB。optimizer の状態は含まない）
assets/videos/      評価動画（deterministic/ と sampling/ に各 50 本）
```

## 既知の限界
- 単一シードの学習経路の結果です。
- 世界モデルは小さなスプライト（クリボー、ノコノコ）との衝突を過小に予測します。ノコノコ接触前の hazard 予測はほぼ 0 です。
- 方策サンプリング時の失敗率（約 7〜8%）は、追加学習をしても下がりませんでした。
- object head は学習時に RAM の情報を使うので、厳密な「ピクセルのみ」の設定ではありません（行動時の入力はピクセルのみ）。
