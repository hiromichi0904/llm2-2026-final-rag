# LLM講座2 2026 最終課題：小さな LLM で質問を分解する RAG

日本語 Wikipedia のチャンクを使う RAG コンペの、最終提出に使った検索・推論のコードと、モデルの学習コードです。
LLM はすべて `Qwen/Qwen3.5-0.8B`（rev `2fc06364715b967f1860aea9cf38778875588b17`）を LoRA で学習し、重みに統合したものです。

## 処理の流れ

2 段の事実をたどる質問（例：「映画 X の監督の出身地は？」）を、0.8B のモデル 4 つで分担して解きます。

```
質問
 ├─ ① 検索（BM25・Ruri v3・BGE-M3 を RRF で統合 → BGE リランカー）
 ├─ ② A：1 つ目の小問を作る（「映画 X の監督は？」）
 ├─ ③ 1 つ目の小問で検索 → 上位 7 件
 ├─ ④ B：上位 7 件から 1 段目の答え（橋渡し）を抜き出す
 ├─ ⑤ C：橋渡しを使って 2 つ目の小問を作る（「監督 Y の出身地は？」）
 ├─ ⑥ 2 つ目の小問で検索（BGE の順位に Ruri の 1 位を差し込む）
 └─ ⑦ 回答モデル：5 件（①から 2・③から 1・⑥から 2）を読んで、答えと chunk_id を出す
```

A・B・C の LLM は検索の中で順に起動・解放し、回答生成の LLM とは同時に立ち上げません。

## フォルダ

| ファイル | 中身 |
|---|---|
| `inference/rag_pipeline.ipynb` | 提出に使った検索・推論（配布の標準コードに上の流れを加えたもの） |
| `training/1_base_jsquad/make_data_jsquad.ipynb` | 1 段目の学習データ（JSQuAD）を作る |
| `training/1_base_jsquad/train_base_jsquad.ipynb` | 1 段目の学習：JSQuAD で回答の形を学習（B と回答モデルの出発点） |
| `training/2_A/train_A_first_subquestion.ipynb` | A の学習 |
| `training/3_B/train_B_bridge_reader.ipynb` | B の学習 |
| `training/4_C/train_C_second_subquestion.ipynb` | C の学習 |
| `training/5_answer/train_answer_037.ipynb` | 回答モデルの材料（037 の組、データ `s2_C_new`、seed 42） |
| `training/5_answer/train_answer_040.ipynb` | 回答モデルの材料（040 の組、データ `both_all`、seed 42） |
| `training/5_answer/train_answer_seeds.ipynb` | 上の 2 組を seed 43・44・45 で学習し直す（6 本） |
| `training/5_answer/merge_answer_models.ipynb` | 8 本を重み付きで混ぜて、最終の回答モデルにする |

## 学習したモデル

| モデル | 出発点 | 学習データ | 行数 | エポック | 学習率 | 最大長 |
|---|---|---|---|---|---|---|
| 1 段目（`base_jsquad`） | Qwen3.5-0.8B | JSQuAD（正解の段落＋ほかの段落 4 件） | 950 | 2 | 1e-4 | 2048 |
| A | Qwen3.5-0.8B | JEMHopQA の構成型から作った「質問 → 1 つ目の小問」 | 264 | 2 | 1e-4 | 2048 |
| B | 1 段目 | JEMHopQA の 1 段目の事実：小問＋検索の上位 7 件 → 答え・chunk_id | 129 | 2 | 1e-4 | 6144 |
| C | Qwen3.5-0.8B | JEMHopQA の構成型から作った「質問＋橋渡し → 2 つ目の小問」 | 339 | 2 | 1e-4 | 2048 |
| 回答モデルの材料（037 の組） | 1 段目 | 本番と同じ流れで作った 5 件 → 答え・chunk_id | 113 | 4 | 5e-5 | 6144 |
| 回答モデルの材料（040 の組） | 1 段目 | 上と同じ形で、1 つ目・2 つ目の事実がそろう行 | 115 | 4 | 5e-5 | 6144 |

- 共通の設定：LoRA（r 16・alpha 32・dropout 0.05、attention と MLP の線形層すべて）、実効バッチ 16（1 × 勾配の累積 16）、warmup 5%、学習率は最後に 0 まで線形に下げる、bf16。
- 損失は assistant の部分だけにかけています。回答モデルでは、chunk_id の数字の損失を、渡した 5 件の chunk_id の中で取る規則にしています。
- 学習データは、JEMHopQA・JSQuAD と配布チャンクから、規則だけで作りました（LLM による合成や、人手で書いた問題・答えは使っていません）。データを作るコードとデータのファイルは、このリポジトリには入れていません。

### 最終の回答モデル（マージ）

037 の組・040 の組を、それぞれ seed 42・43・44・45 で学習した計 8 本を、重みの加重平均で 1 つにしました（`training/5_answer/merge_answer_models.ipynb`）。

- 重み：037 の組 4 本で計 0.4（各 0.10）、040 の組 4 本で計 0.6（各 0.15）
- 計算は float32 で行い、float32 のまま保存しています（推論時は float16 で読み込み）。

## 学習済みモデル（Hugging Face）

| 役割 | リポジトリ |
|---|---|
| A | `hiro0904/qwen3.5-0.8b-multihop-rag-question-decomposer` |
| B | `hiro0904/qwen3.5-0.8b-multihop-rag-bridge-reader` |
| C | `hiro0904/qwen3.5-0.8b-multihop-rag-followup-question-writer` |
| 回答モデル | `hiro0904/qwen3.5-0.8b-multihop-rag-answer-merged` |

## 動かし方

- どのノートブックも Google Colab 用です（学習は L4 または T4、推論は T4 を想定）。
- 先頭の設定のセルの `WORK_DIR`（`/content/drive/MyDrive/your_work_dir`）を、自分の Google ドライブのフォルダに書き換えてください。
- Hugging Face のトークンは、Colab のシークレット `HF_READ_TOKEN` から読みます。
- 学習の順番：`1_base_jsquad` → `2_A`・`3_B`・`4_C`・`5_answer`（`5_answer` は `train_answer_037`・`train_answer_040`・`train_answer_seeds` を学習してから、`merge_answer_models` で混ぜる）。
- 推論の `inference/rag_pipeline.ipynb` は、A・B・C と回答モデルのフォルダを、ドライブの `models/` から読みます。Hugging Face のモデルを使う場合は、設定のセルの各モデルの `model` をリポジトリ名に替えてください。
- 学習したモデルは `WORK_DIR/models/` の下に、次の名前で保存・読み込みします：`base_jsquad`（1 段目）、`A_first_subquestion`、`B_bridge_reader`、`C_second_subquestion`、`answer_<データ>_seed<seed>`（回答モデルの材料 8 本）、`answer_merged`（最終の回答モデル）。
- 公開にあたって、作業用の実行番号やメモのコメントは消し、モデルのフォルダ名を上の読みやすい名前にそろえました（コンペ中に実際に使ったフォルダ名とは異なります）。

## ライセンス

- ベースモデル：Qwen/Qwen3.5-0.8B（Apache-2.0）
- 学習データ：JEMHopQA（CC BY-SA 4.0）、JSQuAD / JGLUE（CC BY-SA 4.0）、コンペの配布チャンク（日本語 Wikipedia 由来、CC BY-SA 4.0）。いずれも、規則による抽出・整形をしています。
