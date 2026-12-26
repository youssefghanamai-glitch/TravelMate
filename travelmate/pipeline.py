"""TravelMate end-to-end: free Arabic query -> structured demand -> filtered
candidates -> hybrid retrieval -> weighted ranking -> Arabic explanation."""
import numpy as np
from . import kb as kbm
from .extract_rules import RuleExtractor
from .validate import validate
from .scoring import hard_filter, dimension_scores, score, contributions, AHP_W
from .retrieval import Hybrid, TFIDFCosine, minmax, DEFAULT_MODEL

CONFIG_WEIGHTS = {
    "paper":        {"D": 0.055, "L": 0.263, "P": 0.118, "C": 0.564},
    "hybrid_fixed": {"D": 0.055, "L": 0.263, "P": 0.118, "C": 0.282, "SEM": 0.282},
}

def fmt_int(n):
    return f"{int(round(n)):,}".replace(",", "،")

class TravelMate:
    def __init__(self, kb=None, cities=None, model_name=DEFAULT_MODEL, radius_km=60.0):
        self.kb = kb if kb is not None else kbm.load_kb()
        self.cities = cities if cities is not None else kbm.load_cities()
        self.radius_km = radius_km
        self.extractor = RuleExtractor(self.cities)
        docs = [p["doc_norm"] for p in self.kb]
        self.index = Hybrid(docs, model_name=model_name)
        self.tfidf_index = TFIDFCosine(docs)          # the course's tf-idf + cosine model

    def demand(self, query, backend="rules", llm=None):
        if backend == "llm" and llm is not None:
            d = llm.parse(query)
        else:
            d = self.extractor.parse(query)
        return validate(d, self.cities)

    def tfidf_scores(self, query, idx):
        """tf-idf cosine scores for a subset of the knowledge base (Lecture 5 model)."""
        return self.tfidf_index.scores(query)[idx]

    def _semantic(self, query, idx, alpha=0.5):
        lex, den = self.index.parts(query)
        lex, den = lex[idx], den[idx]
        return alpha * lex + (1 - alpha) * den, lex, den

    def recommend(self, query, k=5, alpha=0.5, config="hybrid_fixed", weights=None,
                  demand=None, explain=True):
        d = demand if demand is not None else self.demand(query)
        cand = hard_filter(self.kb, d, self.cities, self.radius_km)
        if not cand:
            return {"demand": d.to_dict(), "results": [], "note": "no candidates after hard filtering"}
        ids = {id(p) for p in cand}
        cidx = [i for i, p in enumerate(self.kb) if id(p) in ids]
        w = weights if weights is not None else CONFIG_WEIGHTS.get(config, CONFIG_WEIGHTS["hybrid_fixed"])
        sem_all, lex_all, den_all = self._semantic(query, cidx, alpha)
        s = dimension_scores(cand, d)
        total = score(cand, d, w, sem=sem_all, s=s)
        order = np.argsort(-total)[:k]
        results = []
        for j in order:
            p = cand[j]
            results.append({
                "place": p, "score": float(total[j]),
                "bm25": float(lex_all[j]), "dense": float(den_all[j]), "sem": float(sem_all[j]),
                "contrib": contributions(cand, d, w, sem=sem_all, s=s, i=j),
                "explanation": self.explain(p, d, s, sem_all, j) if explain else "",
            })
        return {"demand": d.to_dict(), "n_candidates": len(cand), "results": results,
                "weights": w, "alpha": alpha}

    def explain(self, p, d, s, sem, j):
        bits = []
        if d.D:
            c = kbm.resolve_city(d.D, self.cities)
            dist = kbm.haversine(p["lat"], p["lon"], c["lat"], c["lon"]) if c else None
            bits.append(f"قريب من {d.D}" + (f" (حوالي {dist:.0f} كم)" if dist is not None else ""))
        if "L" in s:
            bits.append(f"درجة أهميته {p['tier']} والمطلوب {d.L} أو أهم")
        if "P" in s:
            bits.append("سعره مش معروف" if p.get("price_egp") is None
                        else f"تذكرته حوالي {fmt_int(p['price_egp'])} جنيه")
        if "O" in s and p.get("pv12m"):
            bits.append(f"بيتشاف على ويكيبيديا العربية {fmt_int(p['pv12m'])} مرة في السنة")
        if "T" in s and p.get("pv3m"):
            bits.append(f"آخر ٣ شهور {fmt_int(p['pv3m'])} مشاهدة")
        if sem is not None and j < len(sem):
            bits.append(f"تشابه النص العربي مع طلبك {sem[j]*100:.0f}%")
        head = f"{p['name_ar']} ({p['category_ar']}، {p.get('city_major') or p['city']})"
        return head + " — " + "، ".join(bits) + "."
