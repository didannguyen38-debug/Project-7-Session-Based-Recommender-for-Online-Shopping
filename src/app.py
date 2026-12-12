"""Web demo (no extra dependencies): python src/app.py  ->  open http://localhost:8000

Click items to simulate a browsing session; GRU4Rec and SASRec show their next-item picks live.
"""
import argparse, json, os, random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np, torch
from data import load_splits
from models import build

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8000); p.add_argument("--results", default="results")
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
train, _, test, n_items = load_splits()
pop = np.bincount([i for s in train for i in s], minlength=n_items)
POPULAR = [int(i) for i in np.argsort(-pop)[:200] if i > 0]
models = {}
for name, lab in (("gru4rec", "GRU4Rec"), ("sasrec", "SASRec")):
    m = build(name, n_items, d=64, dropout=0.25)
    m.load_state_dict(torch.load(f"{a.results}/{name}_s0_best.pt")); m.eval(); models[lab] = m
TEST_IDX = [i for i, s in enumerate(test) if 6 <= len(s) <= 12]

@torch.no_grad()
def predict(session, k=5):
    out = {}
    x = torch.tensor([session[-50:]])
    for lab, m in models.items():
        sc = m.encode(x)[0, -1] @ m.item_weights().T
        sc[0] = -float("inf")
        pr = torch.softmax(sc, 0); top = pr.topk(k)
        out[lab] = [{"item": int(i), "prob": float(v), "in_session": int(i) in session} for v, i in zip(top.values, top.indices)]
    return out

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/":
            self._send(200, open(f"{HERE}/web/index.html", "rb").read(), "text/html; charset=utf-8")
        elif u.path == "/api/info":
            self._send(200, json.dumps({"n_items": n_items - 1, "popular": POPULAR[:60], "n_test": len(test)}))
        elif u.path == "/api/test_session":
            idx = int(q["idx"][0]) if "idx" in q else random.choice(TEST_IDX)
            self._send(200, json.dumps({"idx": idx, "session": test[idx]}))
        else:
            self._send(404, "{}")
    def do_POST(self):
        if urlparse(self.path).path != "/api/predict": return self._send(404, "{}")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        s = [int(i) for i in body.get("session", []) if 1 <= int(i) < n_items]
        if not s: return self._send(400, json.dumps({"error": "empty session"}))
        self._send(200, json.dumps(predict(s, int(body.get("k", 5)))))
    def log_message(self, *args): pass

if __name__ == "__main__":
    print(f"Demo running at http://localhost:{a.port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
