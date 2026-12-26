"""Arabic text normalisation and tokenisation shared by every stage."""
import re

DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
STOP = set("""في من على عن الي الى مع او و لكن بس كمان كده زي عايز عاوزه ابغى اريد نفسي
حابب نفسى محتاج ابحث ادور عشان علشان عشاني ليه لان لو كان كانت يكون اكون انا انت هو هي
هما احنا فيه فيها دا ده دي دول كمان برضو اوي جدا حدا كتير شويه ممكن يبقى تكون هيكون
the a an and or of in to for with is are i want""".split())

def normalize(s: str) -> str:
    s = DIAC.sub("", s or "")
    s = re.sub(r"[أإآٱ]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = re.sub(r"[^\u0600-\u06FF0-9A-Za-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()

def stem(tok: str) -> str:
    for p in ("وال", "بال", "كال", "لل", "ال"):
        if tok.startswith(p) and len(tok) > len(p) + 2:
            tok = tok[len(p):]
            break
    for suf in ("اتها", "اتهم", "ونه", "تها", "ات", "ون", "ين", "ها", "هم", "ية", "ه", "ي"):
        if tok.endswith(suf) and len(tok) > len(suf) + 3:
            tok = tok[: -len(suf)]
            break
    return tok

def tokens(s: str) -> list:
    out = []
    for t in normalize(s).split():
        if t in STOP or len(t) < 2:
            continue
        out.append(stem(t))
    return out
