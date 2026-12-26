"""Hard-constraint filtering and multidimensional soft matching (paper Section 2.4)."""
import numpy as np
from . import kb as kbm
from .retrieval import minmax

# AHP weights from the paper (Table 2): location, level, price, collective intelligence
AHP_W = {"D": 0.055, "L": 0.263, "P": 0.118, "C": 0.564}

def grade(tier):
    """Paper grades higher = better; our tier 1 = most prominent, so invert."""
    return 4 - int(tier)

def hard_filter(places, demand, cities=None, radius_km=60.0):
    """Eq. 16-19: location, level and price decide which attractions stay."""
    cities = cities or kbm.load_cities()
    out = list(places)
    if demand.D:
        c = kbm.resolve_city(str(demand.D), cities)
        if c is not None:
            out = [p for p in out if kbm.haversine(p["lat"], p["lon"], c["lat"], c["lon"]) <= radius_km]
    if demand.L:
        out = [p for p in out if grade(p["tier"]) >= grade(demand.L)]
    if demand.P is not None:
        out = [p for p in out if p.get("price_egp") is None or p["price_egp"] <= demand.P]
    return out

def dimension_scores(places, demand):
    """s_ik for every dimension the tourist actually mentioned (Eq. 20)."""
    s = {}
    s["D"] = np.ones(len(places))
    if demand.L:
        req = grade(demand.L)
        s["L"] = np.array([(grade(p["tier"]) - req) / req for p in places])
    if demand.P is not None:
        P = float(demand.P)
        vals = []
        for p in places:
            if p.get("price_egp") is None:
                vals.append(0.5)
            else:
                vals.append(max(0.0, (P - p["price_egp"]) / P) if P > 0 else 1.0)
        s["P"] = np.array(vals)
    if demand.O:
        pv = np.array([p.get("pv12m") or 0 for p in places], dtype=float)
        s["O"] = minmax(pv) if pv.max() > 0 else np.full(len(places), 0.5)
        if demand.O == "low":
            s["O"] = 1 - s["O"]
    if demand.T:
        pv = np.array([p.get("pv3m") or 0 for p in places], dtype=float)
        s["T"] = minmax(pv) if pv.max() > 0 else np.full(len(places), 0.5)
        if demand.T == "low":
            s["T"] = 1 - s["T"]
    return s

def collective(s, demand):
    dims = [k for k in ("O", "T") if k in s]
    if not dims:
        return None
    return np.mean([s[k] for k in dims], axis=0)

def score(places, demand, weights, sem=None, s=None):
    """Score_i = H_i * S_i  (Eq. 21-22). `weights` maps dimension -> weight."""
    s = s if s is not None else dimension_scores(places, demand)
    C = collective(s, demand)
    total = np.zeros(len(places))
    used = 0.0
    for dim, w in weights.items():
        if dim == "C":
            if C is None:
                continue
            total += w * C
        elif dim == "SEM":
            if sem is None:
                continue
            total += w * sem
        elif dim in s:
            total += w * s[dim]
        used += w
    return total / used if used else total

def contributions(places, demand, weights, sem=None, s=None, i=0):
    s = s if s is not None else dimension_scores(places, demand)
    C = collective(s, demand)
    out = {}
    for dim, w in weights.items():
        if dim == "C" and C is not None:
            out["C"] = float(w * C[i])
        elif dim == "SEM" and sem is not None:
            out["SEM"] = float(w * sem[i])
        elif dim in s:
            out[dim] = float(w * s[dim][i])
    return out
