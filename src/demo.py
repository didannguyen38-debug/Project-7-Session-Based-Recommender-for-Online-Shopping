"""Demo: simulate a browsing session click by click and show the next-item picks of both models.

python src/demo.py                       # replays a random test session
python src/demo.py --test_idx 42         # replay test session #42
python src/demo.py --session 12,14,5     # your own sequence of item ids
python src/demo.py --interactive         # type item ids one by one
"""
import argparse, os, random, torch
from data import load_splits
from models import build

p = argparse.ArgumentParser()
p.add_argument("--session", default=None); p.add_argument("--test_idx", type=int, default=None)
p.add_argument("--topk", type=int, default=5); p.add_argument("--interactive", action="store_true")
p.add_argument("--seed", type=int, default=7); p.add_argument("--results", default="results")
a = p.parse_args()
_, _, test, n_items = load_splits()
models = {}
for name, lab in (("gru4rec", "GRU4Rec"), ("sasrec", "SASRec")):
    m = build(name, n_items, d=64, dropout=0.25)
    m.load_state_dict(torch.load(f"{a.results}/{name}_s0_best.pt")); m.eval(); models[lab] = m

@torch.no_grad()
def topk(m, seq, k):
    h = m.encode(torch.tensor([seq]))[0, -1]
    sc = h @ m.item_weights().T; sc[0] = -float("inf")
    return sc.topk(k).indices.tolist()

def show(seq, truth=None):
    for t in range(1, len(seq) + 1):
        prefix = seq[:t]
        print(f"\nclick {t}: user views item {prefix[-1]}   (session so far: {prefix})")
        for lab, m in models.items():
            top = topk(m, prefix, a.topk)
            line = ", ".join(f"[{i}]" if (truth and t < len(seq) and i == seq[t]) else str(i) for i in top)
            print(f"   {lab:8s} next-item picks: {line}")
        if truth and t < len(seq): print(f"   actual next click: {seq[t]}   ([x] = model got it in top-{a.topk})")

if a.interactive:
    seq = []
    print("Type an item id (1..%d) per click, empty line to quit." % (n_items - 1))
    while True:
        s = input("> ").strip()
        if not s: break
        seq.append(int(s))
        for lab, m in models.items(): print(f"  {lab:8s} next-item picks: {topk(m, seq, a.topk)}")
elif a.session:
    show([int(x) for x in a.session.split(",")])
else:
    random.seed(a.seed)
    idx = a.test_idx if a.test_idx is not None else random.choice([i for i, s in enumerate(test) if 6 <= len(s) <= 9])
    print(f"Replaying test session #{idx}"); show(test[idx], truth=True)
