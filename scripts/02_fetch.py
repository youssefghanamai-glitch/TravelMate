"""TravelMate data build - stage 1: governorates + place enrichment.

Sources (all open, no API key):
  - OpenStreetMap / Overpass API  : place POIs + governorate assignment
  - Wikidata API                  : labels, sitelinks, heritage designation, instance-of
  - Arabic Wikipedia REST API     : Arabic description extract
  - Wikimedia pageviews API       : real 12-month and 3-month view counts

Every network call is cached under data/cache/ so reruns are free and resumable.
"""
import json, os, sys, time, urllib.request, urllib.parse, hashlib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
CACHE = os.path.join(DATA, "cache")
os.makedirs(CACHE, exist_ok=True)
UA = {"User-Agent": "travelmate-student-project/1.0 (course project; contact: student)"}

def cached_get(url, tag, timeout=30, sleep=0.0):
    key = hashlib.md5(url.encode()).hexdigest()
    p = os.path.join(CACHE, f"{tag}_{key}.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            body = urllib.request.urlopen(req, timeout=timeout).read()
            out = json.loads(body)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False)
            if sleep:
                time.sleep(sleep)
            return out
        except Exception as e:
            if attempt == 2:
                return {"__error__": str(e)}
            time.sleep(1.5)

ENDPOINTS = ["https://overpass-api.de/api/interpreter",
             "https://overpass.private.coffee/api/interpreter",
             "https://overpass.kumi.systems/api/interpreter"]

def overpass(q, tag, t=170):
    key = hashlib.md5(q.encode()).hexdigest()
    p = os.path.join(CACHE, f"ovp_{tag}_{key}.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    data = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for ep in ENDPOINTS:
        for attempt in range(2):
            try:
                req = urllib.request.Request(ep, data=data, headers=UA)
                out = json.loads(urllib.request.urlopen(req, timeout=t).read())
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(out, f, ensure_ascii=False)
                return out
            except Exception as e:
                last = e; time.sleep(2)
    raise RuntimeError(f"overpass failed: {last}")

# ---------- stage: governorates ----------
def stage_gov():
    q = '[out:json][timeout:120];area["ISO3166-1"="EG"]["admin_level"="2"]->.eg;rel["boundary"="administrative"]["admin_level"="4"](area.eg);out tags;'
    d = overpass(q, "govlist")
    govs = []
    for e in d["elements"]:
        t = e["tags"]
        govs.append({"rel_id": e["id"], "name": t.get("name"), "name_ar": t.get("name:ar"),
                     "iso": t.get("ISO3166-2")})
    json.dump(govs, open(os.path.join(DATA, "governorates.json"), "w"), ensure_ascii=False, indent=1)
    print("governorates:", len(govs))

def stage_assign(workers=3):
    """For each governorate, list the place element ids that fall inside it."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    govs = json.load(open(os.path.join(DATA, "governorates.json"), encoding="utf-8"))
    out_path = os.path.join(DATA, "gov_assign.json")
    done = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    todo = [g for g in govs if str(g["rel_id"]) not in done]
    def work(g):
        q = ('[out:json][timeout:150];rel(%d);map_to_area->.a;'
             '(nwr["tourism"]["name"](area.a);nwr["historic"]["name"](area.a);'
             'nwr["leisure"~"^(park|nature_reserve)$"]["name"]["wikidata"](area.a););out ids;') % g["rel_id"]
        d = overpass(q, "gov" + str(g["rel_id"]))
        return g, sorted({e["id"] for e in d["elements"]})
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, g): g for g in todo}
        for f in as_completed(futs):
            g = futs[f]
            try:
                g, ids = f.result()
            except Exception as e:
                print("FAIL", g["name"], e, flush=True); continue
            done[str(g["rel_id"])] = ids
            json.dump(done, open(out_path, "w"))
            print(g["name"], len(ids), flush=True)
    print("assigned governorates:", len(done), "of", len(govs))

# ---------- stage: enrichment ----------
def load_wd():
    p = os.path.join(DATA, "wikidata.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

def stage_wd(batch=50, pause=1.5):
    """Sequential, polite Wikidata fetch (claims + sitelinks) with per-QID cache."""
    sel = json.load(open(os.path.join(DATA, "places_sel.json"), encoding="utf-8"))
    qids = sorted({p["wikidata"] for p in sel if p.get("wikidata")})
    wd = load_wd()
    todo = [q for q in qids if q not in wd]
    print("wd todo", len(todo), "of", len(qids), flush=True)
    for i in range(0, len(todo), batch):
        chunk = todo[i:i+batch]
        url = ("https://www.wikidata.org/w/api.php?action=wbgetentities&format=json&props=labels|sitelinks|claims"
               "&languages=ar|en&ids=" + "|".join(chunk))
        d = None
        for attempt in range(4):
            try:
                d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())
                break
            except Exception as e:
                print("retry", attempt, e, flush=True); time.sleep(5)
        if not d: continue
        for qid, ent in d.get("entities", {}).items():
            claims = ent.get("claims", {}); sl = ent.get("sitelinks", {})
            wd[qid] = {
                "label_ar": (ent.get("labels", {}).get("ar") or {}).get("value"),
                "label_en": (ent.get("labels", {}).get("en") or {}).get("value"),
                "sitelinks": len(sl), "arwiki": (sl.get("arwiki") or {}).get("title"),
                "heritage": [c["mainsnak"].get("datavalue", {}).get("value", {}).get("id")
                             for c in claims.get("P1435", []) if "datavalue" in c.get("mainsnak", {})],
                "instance_of": [c["mainsnak"].get("datavalue", {}).get("value", {}).get("id")
                                for c in claims.get("P31", []) if "datavalue" in c.get("mainsnak", {})],
            }
        json.dump(wd, open(os.path.join(DATA, "wikidata.json"), "w"), ensure_ascii=False)
        print("wd", len(wd), flush=True)
        time.sleep(pause)

def stage_enrich(limit=400, workers=10):
    from concurrent.futures import ThreadPoolExecutor
    places = json.load(open(os.path.join(DATA, "places_sel.json"), encoding="utf-8"))
    wd = load_wd()
    out_path = os.path.join(DATA, "enriched.json")
    enr = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    todo = [p for p in places if p["osm_id"] not in enr or not enr[p["osm_id"]].get("ar_title")][:limit]
    if not todo:
        print("enrichment complete:", len(enr)); return
    def one(p):
        w = wd.get(p.get("wikidata") or "", {})
        title = w.get("arwiki") or (p.get("wikipedia_ar") or "")
        desc = ""; pv12 = pv3 = None
        if title:
            s = cached_get("https://ar.wikipedia.org/api/rest_v1/page/summary/" +
                           urllib.parse.quote(title.replace(" ", "_")), "wiki")
            if "__error__" not in s:
                desc = s.get("extract", ""); title = s.get("title", title)
            pv = cached_get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
                            "ar.wikipedia/all-access/user/%s/monthly/2025010100/2025123100" %
                            urllib.parse.quote(title.replace(" ", "_"), safe=""), "pv")
            if "__error__" not in pv:
                views = [(i["timestamp"], i["views"]) for i in pv.get("items", [])]
                pv12 = sum(v for _, v in views)
                pv3 = sum(v for ts, v in views if ts[:6] >= "202510")
        return p["osm_id"], {"wd": w, "ar_title": title, "desc_ar": desc, "pv12m": pv12, "pv3m": pv3}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (oid, rec) in enumerate(ex.map(one, todo)):
            enr[oid] = rec
            if i % 40 == 39:
                json.dump(enr, open(out_path, "w"), ensure_ascii=False)
    json.dump(enr, open(out_path, "w"), ensure_ascii=False)
    print("enriched", len(enr), "of", len(places),
          "with desc:", sum(1 for v in enr.values() if v.get("desc_ar")))

def stage_desc(batch=40):
    """Arabic Wikipedia intro extracts, 40 titles per request (action API)."""
    places = json.load(open(os.path.join(DATA, "places_sel.json"), encoding="utf-8"))
    wd = load_wd()
    out_path = os.path.join(DATA, "descs.json")
    descs = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    want = {}
    for p in places:
        w = wd.get(p.get("wikidata") or "", {})
        title = w.get("arwiki") or (p.get("wikipedia_ar") or "")
        if title and title not in descs:
            want[title] = p["osm_id"]
    titles = list(want)
    print("desc todo", len(titles), flush=True)
    for i in range(0, len(titles), batch):
        chunk = titles[i:i+batch]
        url = ("https://ar.wikipedia.org/w/api.php?action=query&format=json&prop=extracts&exintro=1"
               "&explaintext=1&redirects=1&titles=" + urllib.parse.quote("|".join(chunk)))
        d = cached_get(url, "ext")
        pages = d.get("query", {}).get("pages", {}) if "__error__" not in d else {}
        norm = {n["to"]: n["from"] for n in d.get("query", {}).get("normalized", [])} if pages else {}
        for pid, pg in pages.items():
            t = pg.get("title")
            if not t: continue
            src = norm.get(t, t)
            oid = want.get(src) or want.get(t)
            descs[src] = {"title": t, "extract": pg.get("extract", ""), "osm_id": oid}
        json.dump(descs, open(out_path, "w"), ensure_ascii=False)
        print("descs", len(descs), flush=True)
        time.sleep(0.6)

def stage_pv(pause=0.15, limit=400, workers=4):
    """Real monthly pageviews per Arabic article (Wikimedia pageviews API)."""
    from concurrent.futures import ThreadPoolExecutor
    out_path = os.path.join(DATA, "pageviews.json")
    pv = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    descs = json.load(open(os.path.join(DATA, "descs.json"), encoding="utf-8"))
    todo = [t for t in descs if t not in pv][:limit]
    print("pv todo", len(todo), "of", len(descs), flush=True)
    def one(t):
        url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/ar.wikipedia/all-access/user/%s"
               "/monthly/2025010100/2025123100" % urllib.parse.quote(t.replace(" ", "_"), safe=""))
        d = cached_get(url, "pv2")
        if "__error__" in d:
            return t, None
        views = [(i["timestamp"], i["views"]) for i in d.get("items", [])]
        return t, {"pv12m": sum(v for _, v in views),
                   "pv3m": sum(v for ts, v in views if ts[:6] >= "202510")}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (t, rec) in enumerate(ex.map(one, todo)):
            pv[t] = rec
            if i % 30 == 29:
                json.dump(pv, open(out_path, "w"), ensure_ascii=False)
            time.sleep(0)
    json.dump(pv, open(out_path, "w"), ensure_ascii=False)
    print("pv done", len(pv), "nonzero", sum(1 for v in pv.values() if v), flush=True)

def stage_cities():
    """City gazetteer from OSM (place=city/town) + nearest-city assignment for every place."""
    import math
    q = ('[out:json][timeout:170];area["ISO3166-1"="EG"]["admin_level"="2"]->.eg;'
         '(nwr["place"="city"]["name"](area.eg);nwr["place"="town"]["name"](area.eg););out center tags;')
    d = overpass(q, "cities")
    cities = []
    for e in d["elements"]:
        t = e["tags"]
        c = e.get("center") or {}
        lat = c.get("lat", e.get("lat")); lon = c.get("lon", e.get("lon"))
        if lat is None or lon is None: continue
        try: pop = int(str(t.get("population", "0")).replace(",", ""))
        except ValueError: pop = 0
        if t.get("place") == "town" and pop < 50000 and "wikidata" not in t:
            continue
        cities.append({"name": t.get("name"), "name_ar": t.get("name:ar"), "lat": lat, "lon": lon,
                       "pop": pop, "wikidata": t.get("wikidata"), "place": t.get("place")})
    seen = {}
    for c in sorted(cities, key=lambda x: -x["pop"]):
        k = (round(c["lat"], 2), round(c["lon"], 2))
        if k not in seen: seen[k] = c
    cities = list(seen.values())
    json.dump(cities, open(os.path.join(DATA, "cities.json"), "w"), ensure_ascii=False, indent=1)
    major = [c for c in cities if c["pop"] >= 150000 or c["place"] == "city"]
    json.dump(major, open(os.path.join(DATA, "major_cities.json"), "w"), ensure_ascii=False, indent=1)
    print("cities:", len(cities), "major:", len(major))
    def hav(a, b, c, d2):
        R = 6371.0
        p1, p2 = math.radians(a), math.radians(c)
        dp = p2 - p1; dl = math.radians(d2 - b)
        h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
        return 2*R*math.asin(math.sqrt(h))
    places = json.load(open(os.path.join(DATA, "places_raw.json"), encoding="utf-8"))
    for p in places:
        best, bd = None, 1e9
        for c in cities:
            dd = hav(p["lat"], p["lon"], c["lat"], c["lon"])
            if dd < bd: bd, best = dd, c
        p["locality"] = best["name"]; p["locality_ar"] = best.get("name_ar") or best["name"]
        best2, bd2 = None, 1e9
        for c in major:
            dd = hav(p["lat"], p["lon"], c["lat"], c["lon"])
            if dd < bd2: bd2, best2 = dd, c
        p["city"] = best2["name"]; p["city_ar"] = best2.get("name_ar") or best2["name"]
        p["city_dist_km"] = round(bd2, 1)
    json.dump(places, open(os.path.join(DATA, "places_raw.json"), "w"), ensure_ascii=False, indent=0)
    import collections
    print("top cities:", collections.Counter(p["city"] for p in places).most_common(12))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gov": stage_gov()
    elif cmd == "assign": stage_assign()
    elif cmd == "cities": stage_cities()
    elif cmd == "desc": stage_desc()
    elif cmd == "pv": stage_pv()
    elif cmd == "wd": stage_wd()
    elif cmd == "enrich": stage_enrich(int(sys.argv[2]) if len(sys.argv) > 2 else 60)
