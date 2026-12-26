"""Rule-based Arabic demand parser (the reproducible baseline for Section 2.1).

Implements the same output contract as the LLM parser: eight fields, None when
the tourist did not mention the field. It is deterministic, needs no model and
runs in milliseconds, which makes the whole pipeline reproducible on CPU.
"""
import re
from .schema import Demand
from .text import normalize
from . import kb as kbm

CITY_ALIASES = {
    "كايرو": "القاهرة", "مصر": "القاهرة", "القاهره": "القاهرة", "الجيزه": "الجيزة",
    "اسكندريه": "الإسكندرية", "الاسكندريه": "الإسكندرية", "اقصر": "الأقصر",
    "شرم": "شرم الشيخ", "الغردقه": "الغردقة", "هرغاده": "الغردقة", "الاقصر": "الأقصر",
    "اسوان": "أسوان", "فيوم": "الفيوم", "سيوه": "سيوة", "دهب": "دهب",
    "مطروح": "مرسى مطروح", "مرسي مطروح": "مرسى مطروح", "بورسعيد": "بورسعيد",
    "السويس": "السويس", "الاسماعيليه": "الإسماعيلية", "اسيوط": "أسيوط",
    "المنيا": "المنيا", "سوهاج": "سوهاج", "قنا": "قنا", "طنطا": "طنطا",
    "المنصوره": "المنصورة", "دمياط": "دمياط", "رشيد": "رشيد", "العلمين": "العلمين",
    "كاترين": "القديسة كاترين", "سانت كاترين": "القديسة كاترين", "ابو سمبل": "أسوان",
    "الجونه": "الغردقة", "سفاجا": "الغردقة",
}

PRICE_PATTERNS = [
    r"(?:ميزانيت[يى]|ميزانيه)\s*(?:حوالي|حدود)?\s*(\d+)",
    r"(?:اقل|تحت|دون|مش\s*اكتر\s*من|لا\s*يزيد\s*(?:عن|علي)|بحد\s*اقصي|بحدود)\s*(?:من\s*)?(\d+)",
    r"(\d+)\s*(?:جنيه|ج\.م|جنية|EGP)",
    r"(?:تذكره|تذكرة|الدخول)\s*(?:بـ?|ب)\s*(\d+)",
]
FREE_WORDS = ["ببلاش", "مجاني", "مجانا", "فري", "بدون فلوس", "من غير فلوس"]

LOW_PATTERNS = {
    "T": [r"(?:مش|غير|بعيد\s*عن)\s*(?:زحمه|مزدحم|زحمة)", r"\bهادي\b", r"\bهاديه\b", r"قليل\s*الزوار"],
    "O": [r"(?:مش|غير)\s*(?:مشهور|معروف)", r"بعيد\s*عن\s*الشهره", r"مش\s*سياحي"],
    "S": [r"تقييمات[هه]?\s*(?:وحشه|سيئه|ضعيفه)", r"الناس\s*بتشتكي"],
}
HIGH_PATTERNS = {
    "O": [r"مشهور(?:ه)?(?:\s*جدا|\s*عالمي[ا]?)?", r"معروف", r"شعبي", r"ترند", r"اشهر"],
    "T": [r"زحمه", r"مزدحم", r"الناس\s*بتروح", r"بيزوروه", r"مليان", r"حيوي"],
    "S": [r"تقييمات[هه]?\s*(?:حلوه|عالي[ه]?|ممتازه)", r"الناس\s*بتمدح", r"اراء\s*حلوه", r"احسن\s*الاماكن"],
}
AGE_PATTERNS = [
    (r"(?:عيال|اطفال|اولادي|ولادي|الاولاد|kids|children)", "kids"),
    (r"(?:شباب|اصحابي|اصدقائي|طلبه)", "adults"),
    (r"(?:كبار|كبر\s*السن|والدي|والدتي|مسنين|seniors)", "seniors"),
    (r"(?:مراهقين|teens|تلاميذ)", "teens"),
    (r"(?:مع\s*(?:مراتي|جوزي|اهلي|العيله|family))", "family"),
]
GENDER_PATTERNS = [(r"(?:بنات|ستات|نساء|female)", "female"), (r"(?:رجاله|رجال|male)", "male")]

def _first_match(patterns, q):
    for p in patterns:
        if re.search(p, q):
            return True
    return False

class RuleExtractor:
    def __init__(self, cities=None):
        self.cities = cities or kbm.load_cities()
        self.city_names = sorted({c["name"] for c in self.cities if c.get("name")}, key=len, reverse=True)

    def parse(self, query: str) -> Demand:
        q = normalize(query)
        d = Demand(query=query, source="rules")
        d.D = self._city(q)
        d.P = self._price(q)
        d.L = self._level(q)
        for field in ("O", "T", "S"):
            if _first_match(LOW_PATTERNS[field], q):
                setattr(d, field, "low")
            elif _first_match(HIGH_PATTERNS[field], q):
                setattr(d, field, "high")
        for pat, label in AGE_PATTERNS:
            if re.search(pat, q):
                d.A = label
                break
        for pat, label in GENDER_PATTERNS:
            if re.search(pat, q):
                d.G = label
                break
        return d

    def _city(self, q):
        for alias, target in sorted(CITY_ALIASES.items(), key=lambda kv: -len(kv[0])):
            if re.search(r"(?<![^\s])" + re.escape(alias) + r"(?![^\s])", q) or \
               (len(alias) > 4 and alias in q):
                for c in self.cities:
                    if normalize(c["name"]) == normalize(target):
                        return c["name"]
        for name in self.city_names:
            n = normalize(name)
            if len(n) < 4:
                continue
            if re.search(r"(?<![^\s])" + re.escape(n) + r"(?![^\s])", q):
                return name
        return None

    def _price(self, q):
        for p in PRICE_PATTERNS:
            m = re.search(p, q)
            if m:
                return float(m.group(1))
        if any(w in q for w in FREE_WORDS):
            return 0.0
        return None

    def _level(self, q):
        if re.search(r"(?:اهم|ايقوني|رئيسي|الدرجه\s*الاولي|افخم|اشهر\s*حاجه)", q):
            return 1
        if re.search(r"(?:اي\s*حاجه|اي\s*مكان|مش\s*مهم|عادي)", q):
            return 3
        if re.search(r"(?:درجه\s*تانيه|مستوي\s*تاني)", q):
            return 2
        return None
