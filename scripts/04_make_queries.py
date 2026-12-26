"""Build the evaluation set: template queries + a small hand-written free-form set.

Gold relevance is derived by rule from the knowledge base (city, category,
prominence), the same way the paper constructs its 200 demand cases; the 12
free-form queries are written by hand with hand-picked gold places.
Splits: dev (used for tuning) / test (used once for the reported table).
"""
import json, os, random
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

CAT_WORDS = {
    "museum": ["متاحف", "متحف", "حاجة متحفية"],
    "archaeological_site": ["آثار", "موقع أثري", "حاجات أثرية"],
    "ruins": ["آثار", "خرايب أثرية"],
    "attraction": ["معالم", "حاجة تتشاف", "أماكن سياحية"],
    "park": ["حدائق", "حديقة"],
    "castle": ["قلاع", "قلعة"],
    "fort": ["قلاع", "حصون"],
    "monument": ["نصب تذكارية", "معالم"],
    "zoo": ["حديقة حيوان"],
    "theme_park": ["مدينة ملاهي"],
}
TEMPLATES = [
    ("عايز أروح {city} وأشوف {cat}، إيه أحسن حاجة؟", {"cat": True}),
    ("أشهر {cat} في {city} عندكم؟", {"cat": True, "L": 1}),
    ("ميزانيتي {price} جنيه وعايز أشوف {cat} في {city}", {"cat": True, "P": "{price}"}),
    ("نفسي في {cat} مشهورة في {city}", {"cat": True, "O": "high"}),
    ("عايز {cat} هادية في {city} بعيد عن الزحمة", {"cat": True, "T": "low"}),
    ("معايا عيال وعايز {cat} في {city}", {"cat": True, "A": "kids"}),
    ("رايح {city} بكرة، إيه {cat} اللي تستاهل؟", {"cat": True}),
    ("ببلاش؟ عايز {cat} من غير فلوس في {city}", {"cat": True, "P": 0}),
    ("{cat} في {city} تقييماتها حلوة", {"cat": True, "S": "high"}),
    ("عايز {cat} زحمة والناس بتروحها في {city}", {"cat": True, "T": "high"}),
]
PRICES = [50, 100, 200, 300]

def gold_by_rule(kb, city, cat, limit=4):
    from travelmate.text import normalize
    rows = [r for r in kb if normalize(r["city"]) == normalize(city)]
    if cat:
        rows = [r for r in rows if r["category"] == cat]
    rows.sort(key=lambda r: (-(r["pv12m"] or 0), r["tier"]))
    return [r["id"] for r in rows[:limit]]

def build():
    kb = json.load(open(os.path.join(DATA, "kb.json"), encoding="utf-8"))
    cities = {}
    for r in kb:
        cities.setdefault(r["city"], []).append(r)
    # only cities with enough places and a usable category spread
    usable = [(c, rs) for c, rs in cities.items() if len(rs) >= 3]
    usable.sort(key=lambda kv: -len(kv[1]))
    rng = random.Random(7)
    out, qi = [], 0
    for city, rs in usable[:8]:
        cats = [c for c in {r["category"] for r in rs} if c in CAT_WORDS]
        cats.sort(key=lambda c: -sum(1 for r in rs if r["category"] == c))
        for cat in cats[:3]:
            for tpl, slots in TEMPLATES[:4]:
                price = PRICES[(qi) % len(PRICES)]
                text = tpl.format(city=city, cat=CAT_WORDS[cat][qi % len(CAT_WORDS[cat])], price=price)
                gold = gold_by_rule(kb, city, cat)
                if len(gold) < 2:
                    continue
                demand = {"D": city, "L": None, "P": None, "O": None, "T": None, "S": None, "A": None, "G": None}
                for k, v in slots.items():
                    if k == "cat":
                        continue
                    demand[k] = price if v == "{price}" else v
                out.append({"id": f"q{len(out):03d}", "text": text, "gold_demand": demand,
                            "relevant": gold, "origin": "template"})
                qi += 1
    # hand-written free-form queries (varied phrasing, explicit gold)
    hand = [
        ("عايز أشوف حاجة تاريخية قديمة جدا في الأقصر، مش مهم السعر",
         {"D": "الأقصر", "L": None, "P": None, "O": None, "T": None, "S": None, "A": None, "G": None},
         ["Q522862", "Q373909", "Q750209"]),
        ("متحف في القاهرة يبقى مشهور وتقييماته حلوة، ميزانيتي ٣٠٠ جنيه",
         {"D": "القاهرة", "L": None, "P": 300, "O": "high", "T": None, "S": "high", "A": None, "G": None},
         ["Q201219", "Q3330629", "Q29017001"]),
        ("معايا ولادي وعايز حاجة تتبسطهم في القاهرة",
         {"D": "القاهرة", "L": None, "P": None, "O": None, "T": None, "S": None, "A": "kids", "G": None},
         ["Q2509245", "Q286446", "Q6392353"]),
        ("رايح الإسكندرية يومين، عايز أشوف القلاع والأماكن القديمة",
         {"D": "الإسكندرية", "L": None, "P": None, "O": None, "T": None, "S": None, "A": None, "G": None},
         ["Q1938065", "Q43244", "Q492487"]),
        ("أهم حاجة في الجيزة، هرم أو حاجة زي كده",
         {"D": "الجيزة", "L": 1, "P": None, "O": None, "T": None, "S": None, "A": None, "G": None},
         ["Q37200", "Q130958", "Q2583681"]),
        ("مكان هادي في أسوان بعيد عن الزحمة ومش غالي",
         {"D": "أسوان", "L": None, "P": None, "O": None, "T": "low", "S": None, "A": None, "G": None},
         ["Q1743861", "Q7833054", "Q959631"]),
        ("عايز حاجة أثرية في الأقصر مش زحمة",
         {"D": "الأقصر", "L": None, "P": None, "O": None, "T": "low", "S": None, "A": None, "G": None},
         ["Q750212", "Q676508", "Q820028"]),
        ("متحف صغير في القاهرة ببلاش",
         {"D": "القاهرة", "L": None, "P": 0, "O": None, "T": None, "S": None, "A": None, "G": None},
         ["Q372088", "Q2420309", "Q12207340"]),
        ("أشهر حدائق القاهرة",
         {"D": "القاهرة", "L": 1, "P": None, "O": None, "T": None, "S": None, "A": None, "G": None},
         ["Q286446", "Q2509245", "Q6392353"]),
        ("عايز أشوف حاجات قبطية قديمة في القاهرة",
         {"D": "القاهرة", "L": None, "P": None, "O": None, "T": None, "S": None, "A": None, "G": None},
         ["Q3438824", "Q2422298", "Q1784177"]),
        ("إيه أحسن حاجة في دهب؟",
         {"D": "دهب", "L": None, "P": None, "O": None, "T": None, "S": None, "A": None, "G": None},
         ["Q885734"]),
        ("عايز مكان مشهور جدا في سيناء",
         {"D": "القديسة كاترين", "L": None, "P": None, "O": "high", "T": None, "S": None, "A": None, "G": None},
         ["Q377485"]),
    ]
    for text, demand, rel in hand:
        out.append({"id": f"q{len(out):03d}", "text": text, "gold_demand": demand,
                    "relevant": rel, "origin": "hand"})
    rng.shuffle(out)
    for i, q in enumerate(out):
        q["id"] = f"q{i:03d}"
        q["split"] = "dev" if i % 3 != 2 else "test"
    json.dump(out, open(os.path.join(DATA, "queries.json"), "w"), ensure_ascii=False, indent=1)
    print("queries:", len(out), "dev", sum(1 for q in out if q["split"] == "dev"),
          "test", sum(1 for q in out if q["split"] == "test"),
          "hand", sum(1 for q in out if q["origin"] == "hand"))
    for q in out[:3]:
        print(q["id"], q["text"], q["relevant"])

if __name__ == "__main__":
    import sys
    sys.path.insert(0, BASE)
    build()
