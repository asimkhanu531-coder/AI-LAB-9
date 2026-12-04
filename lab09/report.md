# Lab 9 Report — Abstractive Text Summarization with Seq2Seq LSTMs

## 1. Training Summary
- **Dataset:** 30,000 rows from Amazon Fine Food Reviews (`max_text_len = 35`, `max_summary_len = 8`), split 80/20 into training and validation sets after deduplication, cleaning, and degenerate-row removal.
- **Architecture:** 3-layer stacked LSTM encoder (`latent_dim = 256`, `embedding_dim = 256`, `dropout = 0.4`) + 1-layer LSTM decoder with Bahdanau global attention (`AttentionLayer`) and `TimeDistributed(Dense(y_voc, activation='softmax'))`.
- **Training Run (Colab T4 GPU):** Stopped via `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)` at **Epoch 16**, restoring weights from **Epoch 14** (`train accuracy: 0.6485`, `val_accuracy: 0.6398`, `val_loss: 2.0344` at epoch 16).

---

## 2. Greedy Decoding BLEU Scores (200 Samples, Smoothed)

| Partition | Cumulative 1-gram | Cumulative 2-gram | Cumulative 3-gram | Cumulative 4-gram |
|---|---|---|---|---|
| **Training Set** | 0.143122 | 0.083417 | 0.053303 | 0.042814 |
| **Test / Validation Set** | 0.079768 | 0.036856 | 0.026755 | 0.022480 |

---

## 3. Home Assignment: Greedy vs. Beam Search Comparison (200 Validation Reviews)

| Strategy | Mean Cumulative BLEU-4 | Total Runtime (s) | Avg Time / Review (s) |
|---|---|---|---|
| **Greedy (`k=1`)** | 0.0225 | 77.08 | 0.3854 |
| **Beam Search (`k=3`)** | 0.0378 | 186.93 | 0.9347 |
| **Beam Search (`k=5`)** | 0.0380 | 301.36 | 1.5068 |

### Runtime & Quality Discussion
- Switching from **Greedy (`k=1`)** to **Beam Search (`k=3`)** improved validation Cumulative BLEU-4 from **0.0225** to **0.0378** (+68% relative), at **2.43x** the runtime (`77.08 s` → `186.93 s`).
- Increasing beam width further from **`k=3` to `k=5`** yielded almost no additional BLEU gain (`0.0378` → `0.0380`) while increasing runtime to **301.36 s** (3.91x greedy), because each decoding step evaluates `k` active hypotheses through `decoder_model.predict`. Beam width `k=3` offers the best quality-to-latency trade-off here.

### Why Greedy Decoding Can Be Locally Optimal Yet Globally Poor
Greedy decoding selects the single highest-probability token $\arg\max_y P(y_t \mid y_{<t}, x)$ at each time step and commits to it permanently. Because language probabilities are sequential and interdependent, an initially high-probability first word (such as a frequent generic word like `"great"`) can lock the decoder into a generic cliché path whose full-sequence probability is lower than an alternative path starting with a slightly less likely first token. Beam search mitigates this myopic commitment by tracking the top-$k$ partial sequences at every step and picking the sequence with the highest length-normalized cumulative log-probability.

---

## 4. Qualitative Inspection Findings
Inspection of generated training samples demonstrates why **BLEU must be paired with qualitative reading**:
- On topic-matching positive reviews (e.g., `"chips great delicious healthier..."` → Reference: `"delicious"`, Predicted: `"great chips"`), the model produces short, plausible summaries.
- However, because positive words like `"great"` and `"product"` dominate the corpus, the model exhibits **positive cliché bias** and produces **factually wrong** predictions on negative reviews:
  - Review: `"gave product one zero option like generic tomato soup ... nasty inedible cans dented complete waste money..."` → Reference: `"disgusting nasty"`, Predicted: `"great product"`.
  - Review: `"got decaf keurig assortment pack enjoyed flavors weak post review"` → Reference: `"no flavor very weak"`, Predicted: `"great coffee"`.
- This confirms that moderate token overlap or n-gram metrics cannot detect sentiment/polarity inversions on short summaries without human inspection.
