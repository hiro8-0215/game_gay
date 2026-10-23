# 関連研究・参考文献リスト

更新日: 2026-08-21  
対象研究: **盤面規模およびゲーム特性がAlphaZero型強化学習の経験的飽和コストに与える影響**

この文書は、論文の「序論」「関連研究」「研究方法」「考察」で使用する文献を、
本研究での役割とともに整理したものである。単なる文献一覧ではなく、どの主張を
どの文献で支えるかを明示する。

---

## 1. 最初に読むべき最重要文献

| 優先 | 文献 | 本研究での役割 |
|---:|---|---|
| 1 | van den Herik et al. (2002) | 状態空間だけでゲームの解決難度を説明できず、decision complexityなどが重要という、本研究の問題意識を直接支える |
| 2 | Jones (2021) | AlphaZero・Hex・盤面サイズ・計算量を扱う最も近い先行研究。本研究との差分説明に必須 |
| 3 | Silver et al. (2018) | AlphaZero方式を採用する根拠とアルゴリズムの原典 |
| 4 | Allis (1994) | 状態空間複雑度、ゲーム木複雑度、ゲームの解決概念を定義する基礎文献 |
| 5 | Neumann & Gros (2022) | AlphaZeroのモデル規模・計算量・棋力のスケーリング研究 |
| 6 | Neumann & Gros (2025) | 実際に訪問される局面のZipf分布を示し、名目状態空間と実効訪問分布の違いを支える |
| 7 | Henderson et al. (2018) | 強化学習におけるseed差、再現性、標準化された報告の必要性 |
| 8 | Agarwal et al. (2021) | 少数runの点推定だけでは不十分で、区間推定が必要という統計的根拠 |
| 9 | Lakens (2017) | 「有意差がない」ではなく、事前に定めた同等性範囲で同等性を評価する考え方 |
| 10 | Takizawa (2023) | 8×8 Othelloの理論値、ゲーム木・局面数の代表値、完全プレイ時の引き分け |

---

## 2. この研究を意義付ける論理と対応文献

### 2.1 AlphaZeroは複数ゲームに転用できる一般的な自己対戦方式である

AlphaZeroは、ゲーム規則以外の人間棋譜や手作業の評価知識に依存せず、自己対戦、policy/value network、
MCTSを組み合わせて複数の完全情報ゲームへ適用された。本研究が同じ学習枠組みを複数ゲームへ転用する
根拠には、Silver et al. (2017, 2018)を用いる。

ただし、本実装は原論文の計算規模や分散構成を完全再現したものではないため、論文中では
「AlphaZeroそのもの」よりも**AlphaZero型学習**または**AlphaZero-style**と表現する。

対応文献: [R1], [R2], [R3], [R4], [R5]

### 2.2 ゲーム規模から必要計算量を予測することには先行研究上の意義がある

Jones (2021)は、AlphaZeroをHexの複数盤面サイズへ適用し、固定計算量で達成できる性能が盤面サイズに
応じて予測可能に変化することを示した。Neumann & Gros (2022)は、Connect FourとPentagoでモデル容量、
計算量、Eloのべき乗則を検討した。したがって「ゲームAIの性能と必要計算量のスケーリング」は既存の
研究課題であり、本研究の大義名分は成立する。

本研究の差分は次である。

- 性能対計算量のfrontierではなく、**最終固定アンカーと同等になるまでの経験的飽和コスト**を測る
- Hexだけでなく、Othello、Kalah、Connect Four、Hexの異なるゲーム族を比較する
- 盤面拡張だけでなく、状態空間代理値、ゲーム木、分岐、ゲーム長、訪問分布とのズレを分析する
- 同一条件のseed変動と、飽和点が一意の定数ではないことを扱う

対応文献: [R6], [R7], [R8]

### 2.3 状態空間だけでは難度を一意に表せない

Allis (1994)は状態空間複雑度とゲーム木複雑度を区別した。van den Herik et al. (2002)は、ゲームを
解くための労力にはstate-space complexityだけでなくdecision complexityが重要であり、先手のinitiativeや
知識ベース探索との相互作用も関係すると論じている。

これは本研究の中心仮説、すなわち「状態空間は粗い規模指標にはなっても、異種ゲーム間のAlphaZero型
学習飽和を単独では精密予測できない可能性がある」を強く意義付ける。ただし、これらは古典的な
**ゲームを解く計算量**の研究であり、**ニューラル自己対戦の学習量**を直接測った研究ではない。
論文では、直接証拠ではなく問題設定の理論的背景として引用する。

対応文献: [R9], [R10], [R11]

### 2.4 名目状態空間より実際の訪問分布が重要である可能性

Neumann & Gros (2025)は、AlphaZeroの学習・推論で現れるゲーム局面の頻度がZipf則に従い、頻出局面から
学習される傾向を報告している。この結果は、同じ名目状態空間でも、自己対戦が訪れる局面の偏りによって
学習効率が変わるという本研究の「実効訪問状態数」「訪問エントロピー」の分析を直接支える。

対応文献: [R8]

### 2.5 seed反復と不確実性の報告が必要である

深層強化学習は初期値やサンプリングによるrun間変動が大きく、少数seedの平均だけでは結論が不安定に
なり得る。Henderson et al. (2018)、Colas et al. (2018)、Agarwal et al. (2021)は、複数seed、区間推定、
生データまたは分布の報告を支持する。

本研究では3 seedの中央値、範囲、生の飽和点、右打ち切りを示す。ただし、3 seedは精密な母集団推定には
少ないため、「ゲーム固有の真値」ではなく「本実験で観測された変動範囲」と書く。

対応文献: [R12], [R13], [R14]

### 2.6 「差がない」と「同等である」は異なる

固定アンカーとの得点率について、単に50%との差が有意でないだけでは同等性を示せない。
Lakens (2017)は、実質的に無視できる差の範囲を事前定義し、その範囲内にあるかを検証するequivalence
testingの考え方を整理している。

本研究の45%–55%帯はこの考え方を参考にした**研究固有の実用同等性帯**である。ただし、現在の
「先後交換ペアをクラスタとした95%信頼区間全体が帯内」という判定は、Lakensの標準的な独立標本TOSTを
そのまま実施したものではない。論文では「同等性検定を完全に実装した」とは書かず、同等性評価の考え方を
採用したと説明する。

対応文献: [R15], [R16]

---

## 3. AlphaZero・強化学習・MCTS

### [R1] AlphaZero原論文

Silver, D., Hubert, T., Schrittwieser, J., et al. (2018). A general reinforcement learning algorithm that masters chess,
shogi, and Go through self-play. *Science, 362*(6419), 1140–1144.  
https://doi.org/10.1126/science.aar6404

**使用箇所:** 序論、AlphaZero型学習の説明、複数ゲームへの一般性。  
**注意:** 本研究の実装規模や評価方法が原論文と同一であるとは書かない。

### [R2] AlphaGo Zero

Silver, D., Schrittwieser, J., Simonyan, K., et al. (2017). Mastering the game of Go without human knowledge.
*Nature, 550*, 354–359.  
https://doi.org/10.1038/nature24270

**使用箇所:** 人間棋譜を用いないtabula-rasa自己対戦、policy/value networkと探索の反復改善。

### [R3] 強化学習の標準教科書

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.  
https://mitpress.mit.edu/9780262039246/reinforcement-learning/

**使用箇所:** 強化学習、報酬、方策、価値関数、Monte Carlo法の基礎定義。

### [R4] UCT

Kocsis, L., & Szepesvári, C. (2006). Bandit based Monte-Carlo planning. In *Machine Learning: ECML 2006*,
LNCS 4212, 282–293.  
https://doi.org/10.1007/11871842_29

**使用箇所:** UCT/MCTSの探索・活用の基礎。AlphaZeroのPUCTと同一ではないため、歴史的基礎として引用する。

### [R5] MCTSサーベイ

Browne, C. B., Powley, E., Whitehouse, D., et al. (2012). A survey of Monte Carlo tree search methods.
*IEEE Transactions on Computational Intelligence and AI in Games, 4*(1), 1–43.  
https://doi.org/10.1109/TCIAIG.2012.2186810

**使用箇所:** MCTSの選択・展開・シミュレーション・逆伝播、分岐数と探索予算の関係。

---

## 4. 最も近いスケーリング研究

### [R6] 盤面サイズと必要計算量を直接扱う最重要先行研究

Jones, A. L. (2021). Scaling scaling laws with board games. *arXiv:2104.03113*.  
https://arxiv.org/abs/2104.03113

**扱い:** 査読誌論文ではなくpreprint。  
**使用箇所:** 本研究に最も近い関連研究。AlphaZeroをHexの複数盤面サイズで評価し、問題サイズ、
訓練計算量、推論時探索量と性能の関係を調べている。  
**本研究との差:** Jonesは固定computeでの性能・compute frontier、本研究は固定プロトコルで最終性能帯へ
到達するまでの世代・局面・NN葉評価・時間と異種ゲーム差を対象とする。

### [R7] AlphaZeroのモデル・compute scaling

Neumann, O., & Gros, C. (2022). Scaling laws for a multi-agent reinforcement learning model.
*arXiv:2210.00849*.  
https://arxiv.org/abs/2210.00849

**扱い:** preprint/OpenReview。  
**使用箇所:** Connect FourとPentagoで、モデル規模・計算量・棋力のべき乗関係を検討した先行研究。
本研究の「計算コストを事前予測する」という実用的意義を支える。  
**本研究との差:** モデル容量を動かす研究であり、ゲーム複雑度代理値から飽和世代を比較する研究ではない。

### [R8] 局面訪問分布とニューラルスケーリング

Neumann, O., & Gros, C. (2025). AlphaZero neural scaling and Zipf's law: A tale of board games and power laws.
*Advances in Neural Information Processing Systems, 38*.  
https://proceedings.neurips.cc/paper_files/paper/2025/hash/54c15a3033686e7999aecd2740c5a7c4-Abstract-Conference.html

**扱い:** NeurIPS 2025査読論文。  
**使用箇所:** 名目状態空間ではなく、訪問頻度分布と学習順序が重要であるという考察。訪問エントロピー、
ユニーク局面率、終盤局面頻度を追加分析する根拠。

### [R8b] 小盤面から大盤面への転移

Ben-Assayag, S., & El-Yaniv, R. (2021). Train on small, play the large: Scaling up board games with AlphaZero and GNN.
*arXiv:2107.08387*.  
https://arxiv.org/abs/2107.08387

**扱い:** preprint。  
**使用箇所:** 盤面サイズ拡張がAlphaZero系研究の独立した課題であること、ネットワークの帰納バイアスや
サイズ間転移によって必要学習時間が変わること。  
**注意:** 本研究はサイズ間転移を行わず各条件を独立学習するため、方法の違いを明記する。

---

## 5. ゲーム複雑度と「解くこと」の基礎文献

### [R9] 状態空間・ゲーム木・解決概念

Allis, L. V. (1994). *Searching for Solutions in Games and Artificial Intelligence*.
Doctoral dissertation, Maastricht University.  
https://doi.org/10.26481/dis.19940923la

**使用箇所:** state-space complexity、game-tree complexity、ultra-weak/weak/strong solutionなどの定義。
複数ゲームの古典的複雑度推定値。  
**注意:** 本研究で使う`3^(N^2)`は到達可能状態数ではなく盤面配置上限であるため、Allisのstate-space
complexityと無条件に同一視しない。

### [R10] 状態空間単独では不足するという最重要文献

van den Herik, H. J., Uiterwijk, J. W. H. M., & van Rijswijck, J. (2002). Games solved: Now and in the future.
*Artificial Intelligence, 134*(1–2), 277–311.  
https://doi.org/10.1016/S0004-3702(01)00152-7

**使用箇所:** 状態空間だけで解決努力を説明できず、decision complexity、先手initiative、知識利用などが
重要であるという、本研究の問題設定。  
**注意:** ゲームを厳密に解く探索コストとAlphaZero型学習の経験的飽和コストは異なる。結果の直接比較には
用いず、複雑度指標が多次元であることの理論背景として用いる。

### [R11] ゲーム木推定の歴史的起点

Shannon, C. E. (1950). Programming a computer for playing chess. *The London, Edinburgh, and Dublin Philosophical
Magazine and Journal of Science, 41*(314), 256–275.  
https://doi.org/10.1080/14786445008521796

**使用箇所:** 巨大なゲーム木を総当たりできないこと、探索削減と評価関数が必要になる歴史的背景。

---

## 6. 強化学習実験の再現性・統計

### [R12] RL再現性

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018).
Deep reinforcement learning that matters. *Proceedings of the AAAI Conference on Artificial Intelligence, 32*(1).  
https://doi.org/10.1609/aaai.v32i1.11694

**使用箇所:** seed、ハイパーパラメータ、実装差、報告標準化、再現性。固定プロトコルとrun設定保存の根拠。

### [R13] 少数runの統計的不確実性

Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. C., & Bellemare, M. G. (2021).
Deep reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information Processing
Systems, 34*.  
https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html

**使用箇所:** 平均値だけでなく不確実性区間や分布を示す必要性。3 seedの限界を明記する根拠。

### [R14] 必要seed数と検出力

Colas, C., Sigaud, O., & Oudeyer, P.-Y. (2018). How many random seeds? Statistical power analysis in deep
reinforcement learning experiments. *arXiv:1806.08295*.  
https://arxiv.org/abs/1806.08295

**扱い:** tutorial preprint。  
**使用箇所:** seed数と統計的誤りの関係。3 seedで精密な確率分布を断定しない理由。

### [R15] 同等性評価の考え方

Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses.
*Social Psychological and Personality Science, 8*(4), 355–362.  
https://doi.org/10.1177/1948550617697177

**使用箇所:** 「差を検出できなかった」と「実質的に同等」を分ける考え方。同等性幅を事前定義する根拠。

### [R16] 同等性検定の補助チュートリアル

Lakens, D., Scheel, A. M., & Isager, P. M. (2018). Equivalence testing for psychological research: A tutorial.
*Advances in Methods and Practices in Psychological Science, 1*(2), 259–269.  
https://doi.org/10.1177/2515245918770963

**使用箇所:** 同等性境界、TOST、信頼区間による解釈の補足。分野は心理統計だが、一般的な同等性推論の方法を
説明する文献として使用する。

---

## 7. ゲーム別の理論結果・数値出典

### 7.1 Othello

#### [R17] 8×8 Othello

Takizawa, H. (2023). Othello is solved. *arXiv:2310.19387*.  
https://arxiv.org/abs/2310.19387

**扱い:** preprint。  
**使用箇所:** 標準8×8の完全プレイが引き分けという理論結果、約`10^28`局面、約`10^58`ゲーム記録という
代表的な規模。  
**注意:** この理論結果と、学習モデル同士が50%前後になる経験的飽和を同一視しない。

#### [R18] 6×6および小型Othello

Takeshita, Y., Sakamoto, M., Ito, T., & Ikeda, S. (2016). Perfect play in miniature Othello.
In *Genetic and Evolutionary Computing*, AISC 388, 281–290.  
https://doi.org/10.1007/978-3-319-23207-2_28

**使用箇所:** 6×6が完全プレイで後手16–20勝となる結果の確認、小型盤面の完全解析。  
**注意:** 4×4の結果を本文に引用する場合は、本文・表でルールがOthelloかReversiか、盤面初期配置、得点規則を
再確認してから確定する。

### 7.2 Kalah

#### [R19] Kalahの完全解析

Irving, G., Donkers, H. H. L. M., & Uiterwijk, J. W. H. M. (2000). Solving Kalah.
*ICGA Journal, 23*, 139–147.  
https://doi.org/10.3233/ICG-2000-23303

**使用箇所:** 1列あたり最大6穴、各穴最大5石までの複数初期条件を完全解析した文献。本研究のKalah(4,4)、
Kalah(6,4)の理論結果照合。  
**注意:** 論文へ最終得点差や状態空間の数値を載せる際は、この論文の該当表と本実装のルール
（capture、追加手番、終局石回収）が一致することを再確認する。

#### [R20] Kalah研究レビュー

Pekař, L., Matušů, R., Andrla, J., & Litschmannová, M. (2020). Review of Kalah game research and the proposition of a novel heuristic–deterministic
algorithm compared to tree-search solutions and human decision-making. *Informatics, 7*(3), 34.  
https://doi.org/10.3390/informatics7030034

**使用箇所:** Kalahのルール、探索研究、代表的な状態空間約`10^13`、ゲーム木約`10^18`の二次資料。
数値の一次出典は同論文の引用先まで追跡する。

### 7.3 Connect Four

#### [R21] 標準7×6 Connect Fourの解

Allis, L. V. (1988). A knowledge-based approach of Connect-Four: The game is solved: White wins.
*ICGA Journal, 11*(4), 165.  
https://doi.org/10.3233/ICG-1988-11410

**使用箇所:** 標準7×6 Connect Fourが先手勝利であること、脅威・強制手順を利用した知識ベース探索。
Connect Fourでは単純な状態数だけでなく脅威構造が重要という考察。

#### [R22] Connect Fourの到達可能状態数

Edelkamp, S., & Kissmann, P. (2008). Symbolic classification of general two-player games.
In *KI 2008: Advances in Artificial Intelligence*, LNCS 5243, 185–192.  
https://doi.org/10.1007/978-3-540-85845-4_23

**使用箇所:** BDDを用いた一般ゲーム状態分類、標準Connect Fourの到達可能状態数
`4,531,985,219,092`の出典候補。  
**注意:** 最終論文では、入手した本文中の表・定義を確認し、手番違い、対称性除去、終局後状態の扱いを脚注に
記載する。数値だけを二次サイトから転記しない。

### 7.4 Hex

#### [R23] Hexは引き分けにならない

Gale, D. (1979). The game of Hex and the Brouwer fixed-point theorem.
*The American Mathematical Monthly, 86*(10), 818–827.  
https://doi.org/10.1080/00029890.1979.11994922

**使用箇所:** Hexでは盤面が埋まれば必ずどちらかの連結が成立し、引き分けがないという理論背景。

#### [R24] 一般化Hexの計算複雑性

Reisch, S. (1981). Hex ist PSPACE-vollständig. *Acta Informatica, 15*, 167–191.  
https://doi.org/10.1007/BF00288964

**使用箇所:** 一般化Hexの勝者判定がPSPACE-completeであること。有限の4×4、6×6、8×8の実測飽和を
直接予測する値ではないが、名目状態数以外の計算複雑性が存在することを示す。

---

## 8. 複雑度数値と引用先の対応

| 条件・数値 | 種類 | 推奨出典 | 論文での書き方 |
|---|---|---|---|
| Othello `3^(N^2)` | 単純盤面配置上限 | 著者計算 | 「各マスを空・黒・白とした粗い上限」と明記 |
| Othello 8×8 約`10^28` | 文献上の代表的局面数 | [R17] | 到達可能数の厳密値ではなく、文献が示す概数として引用 |
| Othello 8×8 約`10^58` | ゲーム記録規模 | [R17] | 状態空間と別列にする |
| 小型Othelloの理論結果 | 完全プレイ結果 | [R18] | 本実装ルールと照合して引用 |
| Kalah(4,4)/(6,4)の解 | 完全プレイ結果 | [R19] | 該当表とルール一致を確認 |
| Kalah 約`10^13`/`10^18` | 状態空間/ゲーム木の代表値 | [R20]と一次引用先 | 二次資料だけで確定せず一次出典を追う |
| Connect Four `4.531985219092e12` | 到達可能状態数 | [R22] | 対称性・終局状態・手番の定義を確認 |
| Connect Four 約`10^21` | ゲーム木概数 | [R9] | 古典的概算であることを明記 |
| Hex `3^(N^2)` | 単純盤面配置上限 | 著者計算 | Othelloと同じ式でも到達規則が違うと明記 |
| Hex 11×11 約`10^57`/`10^98` | 状態空間/ゲーム木概数 | [R9] | `3^121`のraw上限とは別の量 |

### 数値表で必ず付ける列

```text
ゲーム / 条件 / 値 / log10 / 指標種別 / 上限か到達可能数か /
対称性除去の有無 / 手番を数えるか / 出典 / 該当ページまたは表
```

異なる定義の数値を一つの散布図へ置く場合は、図題または注記に
「異種ゲーム間の探索的代理指標比較」と明記する。

---

## 9. 論文の章ごとの引用配置

### 第1章 序論

- AlphaZero型自己対戦の成果: [R1], [R2]
- 未知ゲームで計算量を予測する意義: [R6], [R7]
- 状態空間単独では不足する可能性: [R9], [R10]
- 本研究の新規性: [R6], [R7], [R8], [R8b]との差分として書く

### 第2章 背景・関連研究

- RLの基礎: [R3]
- UCT/MCTS: [R4], [R5]
- AlphaZero: [R1], [R2]
- ゲーム複雑度: [R9], [R10], [R11]
- AlphaZeroスケーリング: [R6], [R7], [R8], [R8b]
- ゲーム別理論結果: [R17]～[R24]

### 第3章 研究方法

- seedと再現性: [R12], [R13], [R14]
- 実用同等性帯の考え方: [R15], [R16]
- ゲーム理論値を診断に使う理由: [R17]～[R24]

### 第5章 考察

- 状態空間モデルからのズレ: [R9], [R10]
- 実効訪問分布: [R8]
- Hexの引き分けなし・一般化複雑性: [R23], [R24]
- Connect Fourの脅威構造: [R21]
- Kalahの追加手番・捕獲と解探索: [R19], [R20]
- seed差の解釈: [R12]～[R14]

---

## 10. 関連研究節で使える文章案

> AlphaZeroは、自己対戦、policy/value network、およびMCTSを統合し、ゲーム固有の人間棋譜に依存せずに
> Chess、Shogi、Goへ適用可能な学習方式を示した [R1, R2]。一方、同方式に必要な計算量は、モデル規模、
> 訓練計算量、推論時探索量、対象問題の規模に依存する。Jones [R6]はHexの盤面サイズを変化させ、
> 固定計算量で達成可能な性能が問題規模に応じて予測可能に変化することを示した。また、Neumann and
> Gros [R7]はConnect FourとPentagoにおけるAlphaZeroの棋力とモデル・計算量のスケーリングを検討した。
> しかし、複数の異種ゲームを共通プロトコルで独立学習し、最終固定モデルとの実用同等性を基準として
> 経験的飽和までの世代数、局面数、探索評価数および実時間を比較する問題は、これらとは異なる。

> 古典的ゲーム研究では、状態空間複雑度とゲーム木複雑度は区別され [R9]、ゲームを解く労力には
> 状態空間だけでなくdecision complexityや先手initiativeも関係すると論じられている [R10]。
> さらに近年、AlphaZeroが訪問するゲーム局面の頻度には強い偏りがあり、頻出局面から学習される傾向が
> 報告されている [R8]。したがって、名目状態空間は学習コストの候補指標ではあるが、それだけで異種
> ゲーム間の学習過程を一意に予測できるとは限らない。本研究は、同一ゲーム内の規模拡張と異種ゲーム間の
> 比較を分けて行い、状態空間の粗い予測力とその限界を実験的に評価する。

---

## 11. 本研究の新規性を安全に表現する方法

### 書いてよい表現

- 「盤面サイズとAlphaZeroの計算量を扱う近接研究は存在するが、本研究は経験的飽和点と異種ゲーム比較を主対象とする」
- 「状態空間、ゲーム木、訪問分布を区別し、固定プロトコル下の飽和コストとの対応を探索的に検討する」
- 「同一ゲーム族内の規模拡張と、異種ゲーム間の外的妥当性を同一実験基盤で比較する」
- 「既存のscaling-law研究を、最終性能帯への到達時点という別の観測量から補完する」

### 避ける表現

- 「世界で初めてである」
- 「先行研究は存在しない」
- 「状態空間と飽和時間の普遍式を証明する」
- 「状態空間が学習時間の原因である」
- 「ゲームを解いた」

文献探索だけでは不存在を証明できないため、新規性は**最も近い文献との差分**として記述する。

---

## 12. 引用前に残っている確認事項

- [ ] `Solving Kalah`の表を確認し、Kalah(4,4)、Kalah(6,4)の得点差と本実装ルールを照合する
- [ ] Connect Fourの`4,531,985,219,092`について、Edelkamp & Kissmann本文の表番号・定義を確認する
- [ ] Allis (1994)の各ゲーム複雑度値について該当ページを記録する
- [ ] Othello 4×4の理論結果について、採用する一次または査読済み出典と得点規則を確定する
- [ ] Hexの状態空間値で`3^(N^2)`上限と文献上のstate-space complexityを同じ列へ混ぜない
- [ ] Jones (2021)、Neumann & Gros (2022)、Ben-Assayag & El-Yaniv (2021)、Takizawa (2023)をpreprintと明記する
- [ ] 45%–55%帯を結果確認後に選んだのではなく、事前の実用同等性幅として根拠を書く
- [ ] 参考文献形式を大学指定のAPA、IEEE、情報処理学会形式などへ最後に統一する

---

## 13. 現段階の文献評価

この研究を最も強く意義付ける組合せは次である。

1. **AlphaZeroはゲーム横断的な自己対戦方式である**: [R1], [R2]
2. **盤面サイズ・モデル・computeと性能のscaling研究は存在する**: [R6], [R7]
3. **状態空間単独ではゲーム難度を説明しきれないという理論的背景がある**: [R9], [R10]
4. **名目状態空間ではなく訪問分布が学習順序へ関係する実証がある**: [R8]
5. **RLの飽和点はseedと評価不確実性を伴うため、複数runと区間報告が必要である**: [R12]～[R16]

したがって本研究は、先行研究を無視した独立テーマではなく、ゲーム複雑度研究とAlphaZero scaling研究の間を
接続し、**固定探索・学習予算下で、どの複雑度指標が経験的飽和コストの予測に使えるかを検証する研究**として
位置付けられる。
