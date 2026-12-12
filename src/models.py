"""GRU4Rec and SASRec in PyTorch.

Both models are *causal sequence encoders*: for a right-padded session batch [B, L] they return a
hidden state per position h_t that summarises items v_1..v_t.  The score of every catalogue item i for
the next click is the dot product <h_t, e_i> with the (shared) item-embedding matrix, trained with a full
softmax cross-entropy loss.  Training on every position at once is equivalent to the usual
([v1],v2), ([v1,v2],v3), ... prefix expansion, but much cheaper.
"""
import math
import torch
import torch.nn as nn


class GRU4Rec(nn.Module):
    """Hidasi et al. (ICLR 2016): GRU over the click sequence.
    Differences from the original paper: full softmax cross-entropy loss instead of TOP1/BPR with
    sampled negatives, and prefix-expanded mini-batches instead of session-parallel mini-batches."""

    def __init__(self, n_items, d=100, n_layers=1, dropout=0.25):
        super().__init__()
        self.emb = nn.Embedding(n_items, d, padding_idx=0)
        self.drop_in = nn.Dropout(dropout)
        self.gru = nn.GRU(d, d, num_layers=n_layers, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.drop_out = nn.Dropout(dropout)
        nn.init.normal_(self.emb.weight, std=0.05)
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def encode(self, x):                      # x: [B, L] right padded
        h, _ = self.gru(self.drop_in(self.emb(x)))
        return self.drop_out(h)               # [B, L, d]

    def item_weights(self):
        return self.emb.weight


class SASRec(nn.Module):
    """Kang & McAuley (ICDM 2018): causal self-attention blocks over the click sequence."""

    def __init__(self, n_items, d=100, n_blocks=2, n_heads=2, dropout=0.25, max_pos=50):
        super().__init__()
        self.d, self.max_pos = d, max_pos
        self.emb = nn.Embedding(n_items, d, padding_idx=0)
        self.pos = nn.Embedding(max_pos, d)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=d,
                                           dropout=dropout, activation="relu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_blocks, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.05)
        nn.init.normal_(self.pos.weight, std=0.05)
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def encode(self, x):
        B, L = x.shape
        pos = torch.arange(L, device=x.device).clamp(max=self.max_pos - 1)   # positions beyond 50 are clipped
        h = self.emb(x) * math.sqrt(self.d) + self.pos(pos)[None]
        h = self.drop(h)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.blocks(h, mask=causal)
        return self.ln(h)

    def item_weights(self):
        return self.emb.weight


def build(name, n_items, **kw):
    return {"gru4rec": GRU4Rec, "sasrec": SASRec}[name](n_items, **kw)
