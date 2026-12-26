"""Ablation: paper baseline -> + semantic dimension -> + tuned alpha -> + tuned weights."""
import json, os, sys, itertools
import numpy as np
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from travelmate.pipeline import TravelMate
from travelmate.evaluate import precompute, run, sda_all
from travelmate.scoring import AHP_W

DATA = os.path.join(BASE, "data")
ALPHAS = [round(a, 2) for a in np.arange(0, 1.01, 0.1)]
TUNED_DIMS = ["D", "L", "P", "O", "T", "SEM"]
GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6]

def norm(w):
    s = sum(w.values()) or 1.0
    return {k: v / s for k, v in w.items()}

def tune_alpha(dev, weights):
    best, ba = -1, None
    for a in ALPHAS:
        m = run(dev, weights, alpha=a)["NDCG@5"]
        if m > best:
            best, ba = m, a
    return ba, best

def tune_weights(dev, alpha, passes=3):
    w = {d: 1.0 / len(TUNED_DIMS) for d in TUNED_DIMS}
    best = run(dev, w, alpha=alpha)["NDCG@5"]
    for _ in range(passes):
        improved = False
        for d in TUNED_DIMS:
            for v in GRID:
                trial = dict(w); trial[d] = v
                trial = norm(trial)
                m = run(dev, trial, alpha=alpha)["NDCG@5"]
                if m > best + 1e-9:
                    best, w, improved = m, trial, True
        if not improved:
            break
    return w, best

def main():
    qs = json.load(open(os.path.join(DATA, "queries.json"), encoding="utf-8"))
    dev_q = [q for q in qs if q["split"] == "dev"]
    test_q = [q for q in qs if q["split"] == "test"]
    tm = TravelMate()
    print(f"kb={len(tm.kb)} queries dev={len(dev_q)} test={len(test_q)}", flush=True)
    dev = precompute(dev_q, tm, ALPHAS)
    test = precompute(test_q, tm, ALPHAS)

    # --- extraction quality (independent of ranking)
    per_field, whole = sda_all(dev)
    print("SDA dev per-field:", {k: round(v, 3) for k, v in per_field.items()}, "whole:", round(whole, 3), flush=True)

    rows = []
    # A. paper: AHP weights, no semantic dimension
    mA = run(test, AHP_W, alpha=None, use_sem=False)
    rows.append(("A. ورقة (AHP, بدون بُعد دلالي)", mA))
    # B. + semantic dimension, fixed weights, alpha = 0.5
    wB = {"D": 0.055, "L": 0.263, "P": 0.118, "C": 0.282, "SEM": 0.282}
    mB = run(test, wB, alpha=0.5)
    rows.append(("B. + بُعد دلالي (alpha=0.5 ثابت)", mB))
    # C. + tuned alpha
    best_a, dev_c = tune_alpha(dev, wB)
    mC = run(test, wB, alpha=best_a)
    rows.append((f"C. + ضبط alpha (alpha={best_a})", mC))
    # D. + tuned weights
    wD, dev_d = tune_weights(dev, best_a)
    mD = run(test, wD, alpha=best_a)
    rows.append(("D. + ضبط الأوزان على dev", mD))
    # retrieval-only comparison with D's weights
    m_lex = run(test, wD, alpha=1.0)
    m_den = run(test, wD, alpha=0.0)
    print("\nAblation (test):")
    for name, m in rows:
        print(f"  {name:<42} P@5={m['P@5']:.3f} NDCG@5={m['NDCG@5']:.3f}")
    print("\nRetrieval comparison (same weights as D):")
    print(f"  BM25 only      P@5={m_lex['P@5']:.3f} NDCG@5={m_lex['NDCG@5']:.3f}")
    print(f"  dense only     P@5={m_den['P@5']:.3f} NDCG@5={m_den['NDCG@5']:.3f}")
    print(f"  hybrid a={best_a} P@5={mD['P@5']:.3f} NDCG@5={mD['NDCG@5']:.3f}")
    print("\nalpha sweep (dev NDCG@5):")
    for a in ALPHAS:
        print(f"  a={a:<5} {run(dev, wB, alpha=a)['NDCG@5']:.4f}")
    out = {"kb_size": len(tm.kb), "n_dev": len(dev_q), "n_test": len(test_q),
           "sda_per_field": per_field, "sda_whole": whole,
           "ablation": [{"name": n, **m} for n, m in rows],
           "best_alpha": best_a, "tuned_weights": wD,
           "retrieval": {"bm25": m_lex, "dense": m_den, "hybrid": mD},
           "alpha_sweep": {str(a): run(dev, wB, alpha=a)["NDCG@5"] for a in ALPHAS},
           "dev_ndcg": {"B": dev_c, "D": dev_d}}
    json.dump(out, open(os.path.join(DATA, "results.json"), "w"), ensure_ascii=False, indent=1)
    print("\nsaved data/results.json")

if __name__ == "__main__":
    main()
