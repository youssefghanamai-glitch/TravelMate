"""Validation and correction of a parsed demand (paper Section 2.1.3).

Three steps, exactly as the paper describes them:
  1. structural check against the field schema (types, ranges, missing keys)
  2. standardisation of values that mean the same thing but look different
  3. regeneration for results that cannot be corrected by rules
     (only when a generator callback is supplied - used by the LLM backend)
"""
from .schema import Demand, ALLOWED, FIELDS
from . import kb as kbm

def _coerce_int(v):
    try:
        return int(round(float(str(v).strip())))
    except Exception:
        return None

def _label(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    table = {"عالي": "high", "عالية": "high", "مرتفع": "high", "كبير": "high", "high": "high",
             "متوسط": "medium", "medium": "medium", "وسط": "medium",
             "منخفض": "low", "قليل": "low", "low": "low", "هادي": "low", "هادئ": "low"}
    return table.get(s, s if s in ("high", "medium", "low") else None)

def validate(d: Demand, cities=None, regenerate=None, max_regen=1) -> Demand:
    cities = cities or kbm.load_cities()
    issues = []

    for k in FIELDS:
        if not hasattr(d, k):
            setattr(d, k, None)
            issues.append(f"missing_field:{k}")

    if d.P is not None:
        p = _coerce_int(d.P)
        if p is None or p < 0:
            issues.append("price_unparsable"); d.P = None
        else:
            d.P = p
    if d.L is not None:
        lv = _coerce_int(d.L)
        if lv not in ALLOWED["L"]:
            issues.append("level_out_of_range"); d.L = None
        else:
            d.L = lv
    for k in ("O", "T", "S"):
        v = getattr(d, k)
        if v is not None:
            lab = _label(v)
            if lab is None:
                issues.append(f"label_invalid:{k}"); setattr(d, k, None)
            else:
                setattr(d, k, lab)
    for k in ("A", "G"):
        v = getattr(d, k)
        if v is not None and str(v).lower() not in ALLOWED[k]:
            issues.append(f"label_invalid:{k}"); setattr(d, k, None)

    if d.D is not None:
        c = kbm.resolve_city(str(d.D), cities)
        if c is None:
            issues.append("city_not_in_gazetteer"); d.D = None
        else:
            d.D = c["name"]

    hard_problems = [i for i in issues if i.startswith(("price_unparsable", "level_out_of_range",
                                                        "label_invalid", "city_not_in_gazetteer"))]
    if hard_problems and regenerate is not None and max_regen > 0:
        d2 = regenerate(d.query, d, issues)
        if d2 is not None:
            d2.issues = issues + ["regenerated"]
            return validate(d2, cities, None, max_regen - 1)

    d.issues = issues
    return d
