"""Data loading for the YOOCHOOSE session dataset (SR-GNN preprocessed format).

The pickle files hold (prefixes, targets): every session [v1..vn] was expanded into
([v1],v2), ([v1,v2],v3), ... ([v1..v(n-1)],vn).  We rebuild whole sessions so that
(a) we can split by *session* (no leakage between train/validation) and
(b) both models can be trained on the same full sequences.
"""
import pickle
import numpy as np


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def rebuild_sessions(prefixes, targets):
    sessions, cur, cur_prefix, cur_t = [], None, None, None
    for x, t in zip(prefixes, targets):
        if cur is not None and len(x) == len(cur_prefix) + 1 and x[:-1] == cur_prefix and x[-1] == cur_t:
            cur = x + [t]
        else:
            if cur is not None:
                sessions.append(cur)
            cur = x + [t]
        cur_prefix, cur_t = x, t
    sessions.append(cur)
    return sessions


def load_splits(data_dir="data", val_frac=0.1):
    """Returns train, val, test as lists of sessions (item ids 1..N, 0 = padding)."""
    tr = rebuild_sessions(*load_pickle(f"{data_dir}/train.pkl"))
    te = rebuild_sessions(*load_pickle(f"{data_dir}/test.pkl"))
    n_val = int(len(tr) * val_frac)          # train file is chronological -> last sessions = validation
    train, val = tr[:-n_val], tr[-n_val:]
    n_items = max(i for s in tr + te for i in s) + 1   # ids start at 1, 0 reserved for padding
    return train, val, te, n_items


def pad_batch(seqs, max_len):
    """Left-pad (SASRec) / keep last max_len items. Returns int64 array [B, max_len]."""
    out = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-max_len:]
        out[i, max_len - len(s):] = s
    return out


def make_samples(sessions, max_len):
    """Prefix -> next item samples (same expansion as the original file)."""
    X, y = [], []
    for s in sessions:
        for k in range(1, len(s)):
            X.append(s[max(0, k - max_len):k])
            y.append(s[k])
    return X, np.array(y, dtype=np.int64)
