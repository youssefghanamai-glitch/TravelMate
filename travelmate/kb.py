"""Load the attraction knowledge base and the city gazetteer (built from open data)."""
import json, math, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

def load_kb():
    with open(os.path.join(DATA, "kb.json"), encoding="utf-8") as f:
        return json.load(f)

def load_cities():
    with open(os.path.join(DATA, "cities.json"), encoding="utf-8") as f:
        return json.load(f)

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))

def resolve_city(name, cities):
    """Map a free-text city mention to a gazetteer entry (Arabic-normalised match)."""
    from .text import normalize
    n = normalize(name)
    if not n:
        return None
    best = None
    for c in cities:
        for cand in (c.get("name"), c.get("name_ar")):
            if not cand:
                continue
            cn = normalize(cand)
            if cn == n:
                return c
            if cn and (cn in n or n in cn) and (best is None or len(cn) > len(normalize(best["name"]))):
                best = c
    return best
