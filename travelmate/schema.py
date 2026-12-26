"""The paper's eight-field structured demand (Section 2.1.1) plus helpers.

Q = {D, L, P, O, T, S, A, G}
hard constraints  Qh = {D, L, P}      soft preferences Qs = {O, T, S, A, G}
Every field is None when the tourist did not mention it (the paper's null rule:
"not mentioned" must never be read as "not preferred").
"""
from dataclasses import dataclass, asdict, field

FIELDS = ["D", "L", "P", "O", "T", "S", "A", "G"]
HARD = ["D", "L", "P"]
SOFT = ["O", "T", "S", "A", "G"]

# allowed values after validation
ALLOWED = {
    "L": [1, 2, 3],                      # 1 = highest prominence tier (paper: A-level grade)
    "O": ["high", "medium", "low"],
    "T": ["high", "medium", "low"],
    "S": ["high", "medium", "low"],
    "A": ["kids", "teens", "adults", "seniors", "family"],
    "G": ["male", "female", "mixed"],
}

FIELD_DOC = {
    "D": "المدينة/المكان المطلوب",
    "L": "أقل درجة أهمية مقبولة (1 = الأهم)",
    "P": "أقصى ميزانية للتذكرة بالجنيه",
    "O": "الشعبية على الإنترنت",
    "T": "شعبية الزيارة (زحمة/هادي)",
    "S": "الرضا/التقييمات",
    "A": "الفئة العمرية/مع مين رايح",
    "G": "النوع",
}

@dataclass
class Demand:
    D: object = None
    L: object = None
    P: object = None
    O: object = None
    T: object = None
    S: object = None
    A: object = None
    G: object = None
    query: str = ""
    source: str = "rules"          # rules | llm
    issues: list = field(default_factory=list)

    def to_dict(self):
        d = {k: getattr(self, k) for k in FIELDS}
        d.update({"query": self.query, "source": self.source, "issues": self.issues})
        return d

    def mentioned(self, k):
        return getattr(self, k) is not None

    @property
    def soft_mentioned(self):
        return [k for k in SOFT if self.mentioned(k)]
