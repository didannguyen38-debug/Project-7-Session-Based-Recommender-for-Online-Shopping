"""Train GRU4Rec / SASRec on YOOCHOOSE. Resumable (checkpoint after every epoch).

python src/train.py --model gru4rec --seed 0 --epochs 12
"""
import argparse, json, os, time, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from data import load_splits
from models import build
from metrics import right_pad, evaluate


def chunked_ce(h, W, y, chunk=2048):
    """Full-softmax cross-entropy over all items, computed in chunks of positions with activation
    checkpointing so that peak memory stays small on a 3 GB machine (mathematically identical)."""
    def part(hc, yc):
        lg = hc @ W.T
        lg[:, 0] = -1e9                          # never predict padding
        return F.cross_entropy(lg, yc, reduction="sum")
    tot = 0.0
    for i in range(0, h.shape[0], chunk):
        tot = tot + checkpoint(part, h[i:i + chunk], y[i:i + chunk], use_reentrant=False)
    return tot / h.shape[0]

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["gru4rec", "sasrec"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--dim", type=int, default=100)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--dropout", type=float, default=0.25)
p.add_argument("--max_len", type=int, default=50)
p.add_argument("--patience", type=int, default=3)
p.add_argument("--time_budget", type=float, default=1e9, help="stop (and save) after this many seconds")
p.add_argument("--tag", default="")
p.add_argument("--data_dir", default="data")
p.add_argument("--out_dir", default="results")
a = p.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
torch.set_num_threads(max(1, os.cpu_count()))
train, val, test, n_items = load_splits(a.data_dir)
name = f"{a.model}{a.tag}_s{a.seed}"
ckpt, logf = f"{a.out_dir}/{name}.pt", f"{a.out_dir}/{name}_log.json"
kw = dict(d=a.dim, dropout=a.dropout)
model = build(a.model, n_items, **kw)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
state = dict(epoch=0, best_mrr=-1, best_ep=0, bad=0, log=[], elapsed=0.0)
if os.path.exists(ckpt):
    c = torch.load(ckpt)
    model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); state = c["state"]
    print(f"resumed {name} at epoch {state['epoch']}")
best_path = f"{a.out_dir}/{name}_best.pt"
train_s = [s[-a.max_len - 1:] for s in train if len(s) >= 2]
t_start = time.time()

while state["epoch"] < a.epochs and state["bad"] < a.patience:
    if time.time() - t_start > a.time_budget:
        print("time budget reached, saving"); break
    model.train(); ep = state["epoch"]
    rng = np.random.RandomState(a.seed * 1000 + ep)
    # length-bucketed batches (shuffle, sort inside big chunks, shuffle batches) -> far less padding
    idx = rng.permutation(len(train_s)); tot, nb, t0 = 0.0, 0, time.time()
    chunk = a.batch * 50
    batches = []
    for c in range(0, len(idx), chunk):
        part = sorted(idx[c:c + chunk], key=lambda j: len(train_s[j]))
        batches += [part[i:i + a.batch] for i in range(0, len(part), a.batch)]
    rng.shuffle(batches)
    for bidx in batches:
        batch = [train_s[j] for j in bidx]
        x = right_pad([s[:-1] for s in batch]); y = right_pad([s[1:] for s in batch])
        h = model.encode(x); m = y > 0
        loss = chunked_ce(h[m], model.item_weights(), y[m])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); tot += loss.item(); nb += 1
    vr, vm = evaluate(model, val)
    state["epoch"] += 1; state["elapsed"] += time.time() - t0
    state["log"].append(dict(epoch=state["epoch"], train_loss=tot / nb, val_recall20=vr, val_mrr20=vm,
                             sec=time.time() - t0))
    print(f"[{name}] ep {state['epoch']} loss {tot/nb:.4f} val R@20 {vr:.4f} MRR@20 {vm:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if vm > state["best_mrr"]:
        state.update(best_mrr=vm, best_ep=state["epoch"], bad=0); torch.save(model.state_dict(), best_path)
    else:
        state["bad"] += 1
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state), ckpt)
    json.dump(dict(args=vars(a), **state), open(logf, "w"), indent=1)

done = state["epoch"] >= a.epochs or state["bad"] >= a.patience
if done and os.path.exists(best_path):
    model.load_state_dict(torch.load(best_path))
    tr, tm, ranks = evaluate(model, test, return_ranks=True)
    vr, vm = evaluate(model, val)
    np.save(f"{a.out_dir}/{name}_test_ranks.npy", ranks)
    res = dict(model=a.model, seed=a.seed, best_epoch=state["best_ep"], val_recall20=vr, val_mrr20=vm,
               test_recall20=tr, test_mrr20=tm, n_params=sum(p.numel() for p in model.parameters()),
               train_sec=state["elapsed"], args=vars(a))
    json.dump(res, open(f"{a.out_dir}/{name}_result.json", "w"), indent=1)
    print("FINAL", json.dumps({k: v for k, v in res.items() if k != "args"}))
