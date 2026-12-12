"""Baselines + full test evaluation + error analysis + figures.  python src/analyze.py"""
import json, numpy as np, torch, scipy.sparse as sp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from data import load_splits
from models import build
from metrics import right_pad, ranks_from_logits

train, val, test, n_items = load_splits()
K = 20
# ---- flat test samples in original order: (session idx, position k, last item, target) ----
sid, pos, last, tgt, rep = [], [], [], [], []
for si, s in enumerate(test):
    for k in range(1, len(s)):
        sid.append(si); pos.append(k); last.append(s[k - 1]); tgt.append(s[k]); rep.append(s[k] in s[:k])
sid, pos, last, tgt, rep = map(np.array, (sid, pos, last, tgt, rep))
N = len(tgt); print("test samples", N)
pop = np.zeros(n_items); 
for s in train:
    for i in s: pop[i] += 1
pop_n = pop / pop.max()

def rank_pess(score, t):   # ties count against the model (pessimistic) -> no free hits from zero-score ties
    sc = score.copy(); sc[:, 0] = -np.inf
    ts = sc[np.arange(len(t)), t]
    return (sc >= ts[:, None]).sum(1)          # includes the target itself -> rank >= 1

def batched(fn, bs=2048):
    out = []
    for i in range(0, N, bs): out.append(fn(np.arange(i, min(N, i + bs))))
    return np.concatenate(out)

# ---- baselines (trained on the same train split) ----
r_pop = batched(lambda ix: rank_pess(np.tile(pop_n, (len(ix), 1)), tgt[ix]))
def spop_scores(ix):
    sc = np.tile(pop_n * 1e-6, (len(ix), 1))
    for r, j in enumerate(ix):
        s = test[sid[j]][:pos[j]]
        for i, c in Counter(s).items(): sc[r, i] += c
    return rank_pess(sc, tgt[ix])
r_spop = batched(spop_scores)
rows, cols = [], []
for si, s in enumerate(train):
    for i in set(s): rows.append(si); cols.append(i)
A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(train), n_items))
C = (A.T @ A).tocsr(); C.setdiag(0); C.eliminate_zeros()
d = np.sqrt(np.asarray(A.sum(0)).ravel()) + 1e-9
C = sp.diags(1 / d) @ C @ sp.diags(1 / d)           # cosine similarity between items
C = C.tocsr()
def knn(ix):
    sc = C[last[ix]].toarray() + pop_n[None] * 1e-9
    return rank_pess(sc, tgt[ix])
r_knn = batched(knn)

# ---- neural models (ranks mapped back to original sample order) ----
def model_ranks(name):
    m = build(name, n_items, d=64, dropout=0.25); m.load_state_dict(torch.load(f"results/{name}_s0_best.pt")); m.eval()
    out = np.zeros(N, dtype=np.int64)
    # sample index of (session, k): sessions are contiguous in the flat arrays
    start = np.zeros(len(test) + 1, dtype=np.int64); start[1:] = np.cumsum([len(s) - 1 for s in test])
    order = np.argsort([len(s) for s in test])
    with torch.no_grad():
        for i in range(0, len(order), 512):
            b = order[i:i + 512]; batch = [test[j] for j in b]
            x = right_pad([s[:-1] for s in batch]); y = right_pad([s[1:] for s in batch])
            h = m.encode(x); W = m.item_weights()
            for r, j in enumerate(b):
                L = len(test[j]) - 1
                out[start[j]:start[j] + L] = ranks_from_logits(h[r, :L] @ W.T, y[r, :L]).numpy()
    return out
r_gru, r_sas = model_ranks("gru4rec"), model_ranks("sasrec")
assert np.abs((r_gru <= K).mean() - json.load(open("results/gru4rec_s0_result.json"))["test_recall20"]) < 1e-6
assert np.abs((r_sas <= K).mean() - json.load(open("results/sasrec_s0_result.json"))["test_recall20"]) < 1e-6

R = {"POP": r_pop, "S-POP": r_spop, "Item-kNN": r_knn, "GRU4Rec": r_gru, "SASRec": r_sas}
mt = lambda r, m=None: (float((r[m] <= K).mean()), float(np.where(r[m] <= K, 1 / r[m], 0).mean())) if m is not None else (float((r <= K).mean()), float(np.where(r <= K, 1 / r, 0).mean()))
main = {k: dict(recall20=mt(v)[0], mrr20=mt(v)[1]) for k, v in R.items()}
print(json.dumps(main, indent=1))

# ---- paired cluster bootstrap (resample test sessions) for SASRec - GRU4Rec ----
rng = np.random.RandomState(0)
start = np.r_[0, np.cumsum(np.bincount(sid, minlength=len(test)))]
def per_sess(v): return np.add.reduceat(v, start[:-1])
cnt = np.diff(start)
h_g, h_s = per_sess((r_gru <= K).astype(float)), per_sess((r_sas <= K).astype(float))
m_g, m_s = per_sess(np.where(r_gru <= K, 1 / r_gru, 0)), per_sess(np.where(r_sas <= K, 1 / r_sas, 0))
dr, dm = [], []
for _ in range(1000):
    b = rng.randint(0, len(test), len(test)); n_ = cnt[b].sum()
    dr.append((h_s[b].sum() - h_g[b].sum()) / n_); dm.append((m_s[b].sum() - m_g[b].sum()) / n_)
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
boot = dict(d_recall_mean=float(np.mean(dr)), d_recall_ci=ci(dr), d_mrr_mean=float(np.mean(dm)), d_mrr_ci=ci(dm))
print(boot)

# ---- error analysis ----
def split_table(groups):
    return {g: dict(n=int(m.sum()), **{n_: dict(zip(("recall20", "mrr20"), mt(R[n_], m))) for n_ in ("S-POP", "Item-kNN", "GRU4Rec", "SASRec")}) for g, m in groups.items()}
by_pos = split_table({"k=1": pos == 1, "k=2": pos == 2, "k=3-4": (pos >= 3) & (pos <= 4), "k=5-9": (pos >= 5) & (pos <= 9), "k>=10": pos >= 10})
by_rep = split_table({"repeat (target already in session)": rep, "new item": ~rep})
tp = pop[tgt]; q = np.percentile(pop[1:], [50, 90])   # item popularity quantiles over catalogue
by_pop = split_table({"tail (bottom 50% items)": tp <= q[0], "mid (50-90%)": (tp > q[0]) & (tp <= q[1]), "head (top 10%)": tp > q[1]})
# where do both models fail?
miss_both = float(((r_gru > K) & (r_sas > K)).mean()); only_s = float(((r_sas <= K) & (r_gru > K)).mean()); only_g = float(((r_gru <= K) & (r_sas > K)).mean())
fail = dict(both_miss=miss_both, only_sasrec_hits=only_s, only_gru_hits=only_g,
            both_miss_repeat_share=float(rep[(r_gru > K) & (r_sas > K)].mean()),
            both_miss_tail_share=float((tp[(r_gru > K) & (r_sas > K)] <= q[0]).mean()),
            both_miss_pos1_share=float((pos[(r_gru > K) & (r_sas > K)] == 1).mean()),
            median_rank_miss_sasrec=float(np.median(r_sas[r_sas > K])),
            frac_rank_21_100_sasrec=float(((r_sas > K) & (r_sas <= 100)).mean()))
stats = dict(train_sessions=len(train), val_sessions=len(val), test_sessions=len(test), items=int(n_items - 1),
             train_clicks=int(sum(map(len, train))), test_samples=int(N), repeat_frac=float(rep.mean()),
             test_avg_len=float(np.mean([len(s) for s in test])), train_avg_len=float(np.mean([len(s) for s in train])))
json.dump(dict(main=main, bootstrap=boot, by_position=by_pos, by_repeat=by_rep, by_popularity=by_pop, failure=fail, stats=stats),
          open("results/summary.json", "w"), indent=1)
np.savez("results/test_ranks_all.npz", pos=pos, rep=rep, tgt=tgt, **{k.replace('-', '_'): v for k, v in R.items()})

# ---- figures ----
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
lg = {n: json.load(open(f"results/{n}_s0_log.json"))["log"] for n in ("gru4rec", "sasrec")}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for n, lab in (("gru4rec", "GRU4Rec"), ("sasrec", "SASRec")):
    e = [x["epoch"] for x in lg[n]]
    ax[0].plot(e, [x["train_loss"] for x in lg[n]], marker="o", label=lab)
    ax[1].plot(e, [x["val_recall20"] for x in lg[n]], marker="o", label=lab)
    ax[2].plot(e, [x["val_mrr20"] for x in lg[n]], marker="o", label=lab)
for a_, t in zip(ax, ("Train loss", "Validation Recall@20", "Validation MRR@20")): a_.set_title(t); a_.set_xlabel("epoch")
ax[0].legend(); plt.tight_layout(); plt.savefig("figures/training_curves.png", dpi=200); plt.close()
names = list(main); x = np.arange(len(names)); fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for a_, key, t in ((ax[0], "recall20", "Recall@20"), (ax[1], "mrr20", "MRR@20")):
    v = [main[n][key] for n in names]; b = a_.bar(x, v, color=["#9aa5b1"] * 3 + ["#2f6fdb", "#e0663a"])
    a_.set_xticks(x); a_.set_xticklabels(names, rotation=20); a_.set_title(t)
    for r_, vv in zip(b, v): a_.text(r_.get_x() + r_.get_width() / 2, vv, f"{vv:.3f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig("figures/main_results.png", dpi=200); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a_, tab, t in zip(ax, (by_pos, by_rep, by_pop), ("by position in session", "repeat vs new item", "by target popularity")):
    labs = list(tab); xx = np.arange(len(labs)); w = 0.38
    a_.bar(xx - w / 2, [tab[l]["GRU4Rec"]["recall20"] for l in labs], w, label="GRU4Rec", color="#2f6fdb")
    a_.bar(xx + w / 2, [tab[l]["SASRec"]["recall20"] for l in labs], w, label="SASRec", color="#e0663a")
    a_.set_xticks(xx); a_.set_xticklabels([l.split(" (")[0] for l in labs], rotation=25, fontsize=8); a_.set_title("Recall@20 " + t, fontsize=9)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig("figures/error_analysis.png", dpi=200); plt.close()
print(json.dumps(dict(by_position=by_pos, by_repeat=by_rep, by_popularity=by_pop, failure=fail, stats=stats), indent=1))
