# Project 7 — Session-Based Recommender for Online Shopping (Team 26)

**GRU4Rec vs SASRec on YOOCHOOSE**, metrics **Recall@20** and **MRR@20**.
Authors: Hoàng Minh Đức (29216562284), Nguyễn Di Đan (29211321747).

## 1. Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Python 3.10+; tested with Python 3.12 and PyTorch 2.15 (CPU only is enough).

## 2. Data
YOOCHOOSE (RecSys Challenge 2015) click sessions, in the pre-processed "SR-GNN" format
(sessions expanded into prefix -> next-item pairs, items re-indexed 1..17,319).
The files are in `data/` (`train.pkl`, `test.pkl`); `./download_data.sh` re-downloads them from
`github.com/RecoHut-Datasets/yoochoose`.

* We rebuild the original sessions from the prefix pairs (`src/data.py`).
* **Split:** the training file is chronological, so the last 10 % of its sessions form the
  **validation** set (model selection / early stopping); the provided test file is the **test** set.
  Validation and test sessions never overlap with training sessions.

| | train | validation | test |
|---|---|---|---|
| sessions | 107,359 | 11,928 | 15,228 |
| next-item samples | 330,433 | 44,610 | 55,405 |
| avg. session length | 4.08 | 4.74 | 4.64 |

17,319 items; every test item occurs in train. We could not verify against the original raw data which
sampling fraction (e.g. 1/64) this file corresponds to; we only report what we measured.

## 3. How to run
```bash
./run_all.sh                       # everything below
python src/train.py --model gru4rec --epochs 12 --dim 64 --batch 512 --lr 2e-3
python src/train.py --model sasrec  --epochs 12 --dim 64 --batch 512 --lr 2e-3
python src/analyze.py              # baselines + test results + error analysis + figures
python src/demo.py                 # demo (see below)
```
Training is resumable (a checkpoint is written after every epoch). Results go to `results/`.

### Demo — simulate a browsing session
```bash
python src/demo.py                         # replay a random test session click by click
python src/demo.py --test_idx 10046        # a specific test session
python src/demo.py --session 339,72,445    # your own click sequence (item ids)
python src/demo.py --interactive           # type clicks one by one
```
At each click it prints the top-5 next-item picks of GRU4Rec and SASRec; `[id]` marks a pick equal to the
item the user really clicked next. Example output: `results/demo_output.txt`. (Item ids are anonymous.)

### Web interface (optional, same models)
```bash
python src/app.py            # then open http://localhost:8000
```
Browse the item grid (or type an item id), watch the session timeline grow, and see the top-5 picks of GRU4Rec
and SASRec side by side with their predicted probabilities. "Replay a test session" steps through a real test
session and outlines the picks that match the true next click. No extra packages needed (Python standard library server).

## 4. Models and protocol
* **Baselines:** POP (global popularity), S-POP (items of the current session first, then popularity),
  Item-kNN (cosine co-occurrence of the last clicked item).
* **GRU4Rec** (Hidasi et al., 2016): 1-layer GRU. **SASRec** (Kang & McAuley, 2018): 2 causal self-attention blocks, 2 heads.
* Same for both: embedding/hidden size 64 (tied item embeddings as output layer), dropout 0.25, Adam lr 2e-3,
  batch 512, full-softmax cross-entropy over all 17,319 items, max 12 epochs, early stopping on validation MRR@20
  (patience 3), seed 0, sequences truncated to the last 50 clicks.
  Deviation from the GRU4Rec paper: cross-entropy instead of TOP1/BPR, no session-parallel mini-batches.
* **Evaluation:** every click after the first in each test session is one sample (55,405 in total); the model ranks
  **all** 17,319 items (no negative sampling, already-seen items are not removed). Recall@20 = share of samples with
  the true item in the top 20; MRR@20 = mean of 1/rank (0 if rank > 20). Ties in baselines count against the model.

## 5. Results (test set, single run, seed 0)
| Model | Recall@20 | MRR@20 |
|---|---|---|
| POP | 0.0461 | 0.0075 |
| S-POP | 0.2937 | 0.1819 |
| Item-kNN | 0.4888 | 0.2047 |
| GRU4Rec | 0.6553 | 0.2736 |
| **SASRec** | **0.6735** | **0.2860** |

SASRec − GRU4Rec: +0.0183 Recall@20 (95 % CI [+0.0156, +0.0209]), +0.0123 MRR@20 (95 % CI [+0.0103, +0.0146]);
paired bootstrap over test sessions (1000 resamples). This reflects sampling noise over test sessions only —
**not** seed-to-seed variance (one training run per model).
Figures: `figures/main_results.png`, `training_curves.png`, `error_analysis.png`.

## 6. Short error analysis
(Full tables in `results/summary.json`.)
1. **Repeated items are easy, new items are hard.** 26.6 % of test clicks revisit an item already in the session.
   For these, SASRec reaches Recall@20 0.918 (GRU4Rec 0.900), but S-POP already gets 0.996. For *new* items
   (73.4 %) Recall@20 is only 0.585 (SASRec) / 0.566 (GRU4Rec).
   On new items Item-kNN has a *higher* MRR@20 (0.224) than both neural models (0.160–0.164): the neural models
   are good at retrieving a candidate set but less precise at the very top for novel items.
2. **Popularity bias.** Recall@20 is 0.715 (SASRec) for the 10 % most popular target items but 0.233 for the
   least popular half; GRU4Rec is worse on the tail (0.140) — SASRec's advantage is largest on mid/tail items.
3. **Session position.** Accuracy falls as sessions get longer (SASRec 0.703 at click 1 → 0.603 for click ≥ 10),
   because long sessions contain more exploratory browsing; both models degrade similarly.
4. **Joint failures.** 28.9 % of samples are missed by both models; of those 26 % occur at the first click
   (a single item of context). When SASRec misses, the median rank of the true item is 84 and 17.5 % of all samples
   are ranked 21–100 — "near misses" that a larger list or re-ranking could recover.
   Only 5.6 % of samples are hit by SASRec alone and 3.7 % by GRU4Rec alone.

## 7. Limitations
Single seed, no hyper-parameter search (small CPU budget), small models (dim 64), no item side information
(the file only contains anonymised item ids, no timestamps or categories), dataset fraction not verified.

## 8. Repository layout
```
src/data.py      loading, session reconstruction, split
src/models.py    GRU4Rec, SASRec
src/train.py     training / early stopping / test evaluation
src/metrics.py   Recall@20, MRR@20 (full ranking)
src/analyze.py   baselines, bootstrap, error analysis, figures
src/demo.py      browsing-session demo (terminal)
src/app.py       web demo server  +  src/web/index.html (UI)
results/         logs, best weights, summary.json, demo output
figures/         plots used in the report
```
## References
Hidasi et al. 2016, *Session-based Recommendations with RNNs*, ICLR. Kang & McAuley 2018, *Self-Attentive Sequential Recommendation*, ICDM.
Wu et al. 2019, *Session-based Recommendation with GNNs* (SR-GNN), AAAI. Ben-Shimon et al. 2015, *RecSys Challenge 2015 and the YOOCHOOSE dataset*.
