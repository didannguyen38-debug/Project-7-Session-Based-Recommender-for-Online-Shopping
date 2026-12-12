import numpy as np
import torch


def right_pad(seqs, max_len=None):
    L = max(len(s) for s in seqs) if max_len is None else max_len
    out = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[:L]
        out[i, :len(s)] = s
    return torch.from_numpy(out)


def ranks_from_logits(logits, target):
    """Rank (1 = best) of the target item among all items; padding item 0 is excluded."""
    logits = logits.clone()
    logits[:, 0] = -float("inf")
    tgt = logits.gather(1, target[:, None])
    return (logits > tgt).sum(1) + 1


@torch.no_grad()
def evaluate(model, sessions, k=20, batch_size=512, return_ranks=False):
    """Next-item evaluation on every position of every session (identical to the prefix expansion
    ([v1],v2),([v1,v2],v3),... of the dataset): Recall@k and MRR@k over the FULL catalogue."""
    model.eval()
    order = np.argsort([len(s) for s in sessions])           # bucket by length -> little padding
    W = model.item_weights()
    all_ranks = []
    for i in range(0, len(order), batch_size):
        batch = [sessions[j] for j in order[i:i + batch_size]]
        x = right_pad([s[:-1] for s in batch])
        y = right_pad([s[1:] for s in batch])
        h = model.encode(x)
        mask = y > 0
        hm, ym = h[mask], y[mask]
        for c in range(0, hm.shape[0], 4096):                       # chunk positions: bounded memory
            all_ranks.append(ranks_from_logits(hm[c:c + 4096] @ W.T, ym[c:c + 4096]))
    ranks = torch.cat(all_ranks).numpy()
    rec = float((ranks <= k).mean())
    mrr = float(np.where(ranks <= k, 1.0 / ranks, 0.0).mean())
    return (rec, mrr, ranks) if return_ranks else (rec, mrr)


def metrics_from_ranks(ranks, k=20):
    return float((ranks <= k).mean()), float(np.where(ranks <= k, 1.0 / ranks, 0.0).mean())
