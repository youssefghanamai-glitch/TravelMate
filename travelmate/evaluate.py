"""Metrics and the ablation harness: P@5, NDCG@5, and structured demand accuracy (SDA)."""
import json, os
import numpy as np
from . import kb as kbm
from .scoring import hard_filter, dimension_scores, score
from .retrieval import minmax
from .schema import FIELDS

def p_at_k(ranked_ids, relevant, k=5):
    rel = set(relevant)
    hits = sum(1 for i in ranked_ids[:k] if i in rel)
    return hits / min(k, len(rel)) if rel else 0.0

def recall_at_k(ranked_ids, relevant, k=5):
    rel = set(relevant)
    return sum(1 for pid in ranked_ids[:k] if pid in rel) / len(rel) if rel else 0.0

def ndcg_at_k(ranked_ids, relevant, k=5):
    rel = set(relevant)
    dcg = sum(1.0 / np.log2(i + 2) for i, pid in enumerate(ranked_ids[:k]) if pid in rel)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(rel))))
    return float(dcg / ideal) if ideal else 0.0

def sda(pred, gold):
    """Structured demand extraction accuracy: per-field exact match + whole record."""
    per = {}
    for f in FIELDS:
        per[f] = float(pred.get(f) == gold.get(f))
    whole = float(all(per[f] == 1.0 for f in FIELDS))
    return per, whole

def precompute(queries, tm, alphas=None):
    """Cache candidates, dimension scores and retrieval parts for every query."""
    alphas = alphas if alphas is not None else [round(a, 2) for a in np.arange(0, 1.01, 0.1)]
    out = []
    for q in queries:
        d = tm.demand(q["text"])
        cand = hard_filter(tm.kb, d, tm.cities, tm.radius_km)
        ids = {id(p) for p in cand}
        cidx = [i for i, p in enumerate(tm.kb) if id(p) in ids]
        lex, den = tm.index.parts(q["text"])
        lex, den = lex[cidx], den[cidx]
        tfn = minmax(tm.tfidf_scores(q["text"], cidx)) if cand else lex
        rec = {"q": q, "demand": d, "cand": cand, "ids": [p["id"] for p in cand],
               "s": dimension_scores(cand, d) if cand else {},
               "lex": lex, "den": den, "tfidf": tfn,
               "sem": {a: a * lex + (1 - a) * den for a in alphas}}
        out.append(rec)
    return out

def run(pre, weights, alpha=None, k=5, use_sem=True, signal="hybrid"):
    ps, ns, rs = [], [], []
    for r in pre:
        if not r["cand"]:
            ps.append(0.0); ns.append(0.0); rs.append(0.0); continue
        if use_sem and signal == "tfidf":
            sem = r["tfidf"]
        else:
            sem = r["sem"][alpha] if (use_sem and alpha is not None) else None
        total = score(r["cand"], r["demand"], weights, sem=sem, s=r["s"])
        order = np.argsort(-total)[:k]
        ranked = [r["ids"][i] for i in order]
        ps.append(p_at_k(ranked, r["q"]["relevant"], k))
        ns.append(ndcg_at_k(ranked, r["q"]["relevant"], k))
        rs.append(recall_at_k(ranked, r["q"]["relevant"], k))
    return {"P@5": float(np.mean(ps)), "NDCG@5": float(np.mean(ns)), "Recall@5": float(np.mean(rs))}

def sda_all(pre):
    per_field = {f: [] for f in FIELDS}
    whole = []
    for r in pre:
        p, w = sda(r["demand"].to_dict(), r["q"]["gold_demand"])
        for f in FIELDS:
            per_field[f].append(p[f])
        whole.append(w)
    return {f: float(np.mean(v)) for f, v in per_field.items()}, float(np.mean(whole))
