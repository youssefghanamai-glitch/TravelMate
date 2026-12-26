"""Fair retrieval comparison: identical weight-tuning procedure for BM25, dense, hybrid."""
import json, os, sys
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE); sys.path.insert(0, os.path.join(BASE, "scripts"))
import numpy as np
from travelmate.pipeline import TravelMate
from travelmate.evaluate import precompute, run
from scripts_util import tune_weights, tune_alpha, ALPHAS

DATA = os.path.join(BASE, "data")
qs = json.load(open(os.path.join(DATA, "queries.json"), encoding="utf-8"))
dev_q = [q for q in qs if q["split"] == "dev"]; test_q = [q for q in qs if q["split"] == "test"]
tm = TravelMate()
dev = precompute(dev_q, tm, ALPHAS); test = precompute(test_q, tm, ALPHAS)
wB = {"D": 0.055, "L": 0.263, "P": 0.118, "C": 0.282, "SEM": 0.282}
a_hyb, _ = tune_alpha(dev, wB)
res = {}
for name, a, sig in (("bm25", 1.0, "hybrid"), ("dense", 0.0, "hybrid"),
                     ("hybrid", a_hyb, "hybrid"), ("tfidf_cosine", None, "tfidf")):
    w, devscore = tune_weights(dev, a, signal=sig)
    m = run(test, w, alpha=a, signal=sig)
    res[name] = {"alpha": a, "signal": sig, "weights": w, "dev_ndcg": devscore, **m}
    print(f"{name:<13} a={a} dev={devscore:.3f} test P@5={m['P@5']:.3f} "
          f"R@5={m['Recall@5']:.3f} NDCG@5={m['NDCG@5']:.3f}")
out = json.load(open(os.path.join(DATA, "results.json"), encoding="utf-8"))
out["retrieval_fair"] = res
json.dump(out, open(os.path.join(DATA, "results.json"), "w"), ensure_ascii=False, indent=1)
print("merged into results.json")
