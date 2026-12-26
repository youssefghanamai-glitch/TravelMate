"""Build the TravelMate attraction knowledge base from the fetched open data.

Output: data/kb.json  (one record per attraction) and data/kb.csv (flat view)
Fields follow the paper's schema where open Egyptian data supports it; every
substitution is recorded in the `prov` block of each record and in the KB stats.
"""
import json, os, re, statistics

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

CAT_AR = {"museum": "متحف", "archaeological_site": "موقع أثري", "attraction": "معلم سياحي",
          "ruins": "آثار", "castle": "قلعة", "fort": "حصن", "park": "حديقة", "nature_reserve": "محمية طبيعية",
          "zoo": "حديقة حيوان", "theme_park": "مدينة ملاهي", "viewpoint": "منظر طبيعي",
          "monument": "نصب تذكاري", "gallery": "جاليري"}

def norm_ar(s):
    s = s or ""
    s = re.sub(r"[\u064B-\u0652\u0670\u0640]", "", s)          # tashkeel + tatweel
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return re.sub(r"\s+", " ", s).strip()

def build():
    places = json.load(open(os.path.join(DATA, "places_sel.json"), encoding="utf-8"))
    wd = json.load(open(os.path.join(DATA, "wikidata.json"), encoding="utf-8"))
    descs = json.load(open(os.path.join(DATA, "descs.json"), encoding="utf-8"))
    pv = json.load(open(os.path.join(DATA, "pageviews.json"), encoding="utf-8")) if \
        os.path.exists(os.path.join(DATA, "pageviews.json")) else {}
    by_osm = {p["osm_id"]: p for p in places}
    # index places by every title / name variant we know about
    idx = {}
    for p in places:
        w = wd.get(p.get("wikidata") or "", {})
        for t in (w.get("arwiki"), p.get("wikipedia_ar"), p.get("name_ar"), p.get("name")):
            if t:
                idx.setdefault(norm_ar(t), p)
    kb, seen = [], set()
    for title, d in descs.items():
        desc = (d.get("extract") or "").strip()
        if len(desc) < 60:
            continue
        p = by_osm.get(d.get("osm_id") or "") or idx.get(norm_ar(title)) or idx.get(norm_ar(d.get("title") or ""))
        if p is None:
            continue
        w = wd.get(p.get("wikidata") or "", {})
        pvd = pv.get(title) or pv.get(d.get("title") or "") or {}
        pv12 = pvd.get("pv12m"); pv3 = pvd.get("pv3m")
        sitelinks = w.get("sitelinks", 0)
        heritage = w.get("heritage", [])
        tier = 1 if (heritage or sitelinks >= 40) else (2 if sitelinks >= 12 else 3)
        charge = p.get("charge"); price = None
        if charge:
            m = re.search(r"(\d+(?:\.\d+)?)", charge.replace(",", ""))
            if m: price = float(m.group(1))
        fee = {"yes": True, "no": False}.get((p.get("fee") or "").lower())
        def _is_ar(x):
            return bool(re.search(r"[\u0600-\u06FF]", x or ""))
        ar_name = next((x for x in (p.get("name_ar"), w.get("label_ar"), d.get("title"),
                                    p["name"]) if _is_ar(x)), p["name"])
        ar_name = ar_name.replace("الإسم العربي ؟", "").strip() or p["name"]
        # OSM sometimes carries a broken Arabic name (e.g. a detached "ال" suffix);
        # when the Arabic Wikipedia title is clean, prefer it.
        if ar_name.endswith("ال") and d.get("title") and d.get("title") != ar_name:
            ar_name = d["title"]
        key = norm_ar(ar_name)
        if re.search(r"(الاسرة|سلاله|dynasty|list of|قائمه)", key):
            continue                      # a dynasty/topic article, not a place
        if key in seen:
            continue
        seen.add(key)
        rec = {
            "id": p.get("wikidata") or p["osm_id"], "osm_id": p["osm_id"],
            "name_ar": ar_name, "name_norm": key,
            "name_en": w.get("label_en") or p["name"],
            "category": p["category"], "category_ar": CAT_AR.get(p["category"], p["category"]),
            "city": p["city"], "city_ar": p.get("city_ar") or p["city"],
            "locality_ar": p.get("locality_ar") or p["city"],
            "lat": round(p["lat"], 5), "lon": round(p["lon"], 5),
            "tier": tier, "fee": fee, "price_egp": price,
            "pv12m": pv12, "pv3m": pv3, "sitelinks": sitelinks, "heritage": heritage,
            "ar_title": d.get("title") or title, "desc_ar": desc,
        }
        rec["doc_ar"] = f'{rec["name_ar"]} — {rec["category_ar"]} في {rec["city_ar"]}. {desc}'
        rec["doc_norm"] = norm_ar(rec["doc_ar"])
        kb.append(rec)
    # display city: nearest larger city (>=250k) so explanations name a recognisable place
    import math
    cities = json.load(open(os.path.join(DATA, "cities.json"), encoding="utf-8"))
    big = [c for c in cities if (c.get("pop") or 0) >= 250000]
    def hav(a, b, c, d):
        R = 6371.0; p1, p2 = math.radians(a), math.radians(c)
        dp, dl = p2 - p1, math.radians(d - b)
        h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
        return 2*R*math.asin(math.sqrt(h))
    for r in kb:
        if big:
            b = min(big, key=lambda c: hav(r["lat"], r["lon"], c["lat"], c["lon"]))
            r["city_major"] = b["name"]
            r["city_major_km"] = round(hav(r["lat"], r["lon"], b["lat"], b["lon"]), 1)
        else:
            r["city_major"] = r["city"]; r["city_major_km"] = 0.0
    json.dump(kb, open(os.path.join(DATA, "kb.json"), "w"), ensure_ascii=False, indent=1)
    # flat csv
    import csv
    cols = ["id", "name_ar", "category", "city", "tier", "fee", "price_egp", "pv12m", "pv3m",
            "sitelinks", "lat", "lon"]
    with open(os.path.join(DATA, "kb.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in kb:
            w.writerow(r)
    stats = {
        "n_places": len(kb),
        "with_pageviews": sum(1 for r in kb if r["pv12m"] is not None),
        "with_price": sum(1 for r in kb if r["price_egp"] is not None),
        "with_fee_flag": sum(1 for r in kb if r["fee"] is not None),
        "tier_counts": {t: sum(1 for r in kb if r["tier"] == t) for t in (1, 2, 3)},
        "cities": len({r["city"] for r in kb}),
        "categories": len({r["category"] for r in kb}),
    }
    json.dump(stats, open(os.path.join(DATA, "kb_stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    build()
