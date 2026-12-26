"""TravelMate web UI - one page, standard library only.

Run:  python3 app/server.py            -> http://127.0.0.1:8000
      python3 app/server.py --port 8080

The page posts one Arabic sentence and gets back: the eight extracted fields
(empty ones marked as "not mentioned"), how many places each hard constraint
removed, and the ranked places with the reason for each.
"""
import argparse, json, os, sys, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from travelmate.pipeline import TravelMate            # noqa: E402
from travelmate.scoring import hard_filter            # noqa: E402
from travelmate import kb as kbm                      # noqa: E402
from travelmate.schema import Demand                  # noqa: E402

APP = None

LABELS = {
    "D": "المكان", "L": "أقل درجة أهمية", "P": "أقصى ميزانية",
    "O": "الشعبية على الإنترنت", "T": "شعبية الزيارة", "S": "تقييمات الناس",
    "A": "مع مين رايح", "G": "النوع",
}
LEVEL = {1: "الأهم بس", 2: "متوسط أو أهم", 3: "أي حاجة"}
FEEL = {"high": "عالية", "medium": "متوسطة", "low": "منخفضة"}
AGE = {"kids": "مع عيال", "teens": "مراهقين", "adults": "شباب", "seniors": "كبار السن", "family": "العائلة"}
GENDER = {"male": "رجالة", "female": "بنات", "mixed": "مختلط"}
CAT = {"museum": "متحف", "archaeological_site": "موقع أثري", "attraction": "معلم سياحي",
       "ruins": "آثار", "castle": "قلعة", "fort": "حصن", "park": "حديقة",
       "nature_reserve": "محمية طبيعية", "zoo": "حديقة حيوان", "theme_park": "مدينة ملاهي",
       "monument": "نصب تذكاري", "gallery": "جاليري", "viewpoint": "منظر طبيعي"}

def num(n):
    return f"{int(round(n)):,}"

def field_value(k, v):
    if k == "L":
        return LEVEL.get(int(v), str(v))
    if k in ("O", "T", "S"):
        return FEEL.get(v, str(v))
    if k == "A":
        return AGE.get(v, str(v))
    if k == "G":
        return GENDER.get(v, str(v))
    if k == "P":
        return "ببلاش" if float(v) == 0 else f"{num(v)} جنيه"
    return str(v)

def demand_view(d):
    out = []
    for k in ["D", "L", "P", "O", "T", "S", "A", "G"]:
        v = getattr(d, k)
        out.append({"label": LABELS[k], "value": field_value(k, v) if v is not None else None,
                    "mentioned": v is not None})
    return out

def filter_steps(d):
    """How many places each hard constraint removes, in the order they are applied."""
    tm = APP
    def clone(**kw):
        x = Demand(query=d.query)
        for k in ["D", "L", "P", "O", "T", "S", "A", "G"]:
            setattr(x, k, getattr(d, k))
        for k, v in kw.items():
            setattr(x, k, v)
        return x
    total = len(tm.kb)
    steps = []
    cur = total
    if d.D:
        n = len(hard_filter(tm.kb, clone(L=None, P=None), tm.cities, tm.radius_km))
        steps.append({"label": f"برّه {d.D}", "removed": cur - n, "left": n, "zero": cur == n}); cur = n
    if d.L:
        n = len(hard_filter(tm.kb, clone(P=None), tm.cities, tm.radius_km))
        steps.append({"label": "أقل من الدرجة المطلوبة", "removed": cur - n, "left": n, "zero": cur == n}); cur = n
    if d.P is not None:
        n = len(hard_filter(tm.kb, clone(), tm.cities, tm.radius_km))
        steps.append({"label": "أغلى من الميزانية", "removed": cur - n, "left": n, "zero": cur == n}); cur = n
    return steps, cur

def reason_lines(p, d, r):
    bits = []
    if d.D:
        c = kbm.resolve_city(d.D, APP.cities)
        if c:
            km = kbm.haversine(p["lat"], p["lon"], c["lat"], c["lon"])
            bits.append(f"على بعد {km:.0f} كم من {d.D}")
    if d.L:
        bits.append({1: "من أهم الأماكن في مصر", 2: "مكان معروف ومهم"}.get(p["tier"], "مكان أقل شهرة"))
    if p.get("price_egp") is not None:
        bits.append(f"تذكرته {num(p['price_egp'])} جنيه")
    if d.O and p.get("pv12m"):
        bits.append(f"يتشاف على ويكيبيديا العربية {num(p['pv12m'])} مرة في السنة")
    if d.T and p.get("pv3m"):
        bits.append(f"آخر ٣ شهور {num(p['pv3m'])} مشاهدة")
    elif d.T:
        bits.append("مفيش بيانات زيارات للمكان ده، فمقدرناش نحكم على الزحمة")
    bits.append(f"تشابه وصفه مع كلامك {r['sem'] * 100:.0f}%")
    return bits

def recommend(query):
    res = APP.recommend(query, k=len(APP.kb))
    d = APP.demand(query)
    steps, left = filter_steps(d)
    results = []
    for i, r in enumerate(res["results"], 1):
        p = r["place"]
        results.append({
            "rank": i, "name": p["name_ar"],
            "kind": f'{CAT.get(p["category"], p["category_ar"])} · {p["city"]}',
            "score": round(r["score"] * 100),
            "reasons": reason_lines(p, d, r),
        })
    return {"query": query, "fields": demand_view(d),
            "steps": steps, "left": left, "total": len(APP.kb),
            "results": results,
            "note": res.get("note")}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")   # allow index.html opened as a file
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path in ("/", "/index.html"):
            with open(os.path.join(ROOT, "app", "index.html"), encoding="utf-8") as f:
                return self._send(200, f.read(), "text/html")
        if u.path == "/api/recommend":
            q = (urllib.parse.parse_qs(u.query).get("q") or [""])[0].strip()
            if not q:
                return self._send(400, json.dumps({"error": "empty"}, ensure_ascii=False), "application/json")
            try:
                body = json.dumps(recommend(q), ensure_ascii=False)
                return self._send(200, body, "application/json")
            except Exception as e:
                return self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False), "application/json")
        # Static files: only inside app/, only known-safe types, no traversal.
        rel = urllib.parse.unquote(u.path).lstrip("/")
        if rel == "bg.jpg" or rel.startswith(("assets/", "fonts/")):
            app_dir = os.path.realpath(os.path.join(ROOT, "app"))
            full = os.path.realpath(os.path.join(app_dir, rel))
            types = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                     ".webp": "image/webp", ".ttf": "font/ttf", ".woff2": "font/woff2"}
            ctype = types.get(os.path.splitext(full)[1].lower())
            if ctype and full.startswith(app_dir + os.sep) and os.path.isfile(full):
                with open(full, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                return self.wfile.write(data)
        self._send(404, "not found", "text/plain")

def main():
    global APP
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    print("بنجهّز الأماكن والموديل...", flush=True)
    APP = TravelMate()
    print(f"جاهز على http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()

if __name__ == "__main__":
    main()