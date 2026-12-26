"""LLM demand extraction: the paper's four-part prompt (Section 2.1.2) with a
validation/correction loop (Section 2.1.3).

The paper uses DeepSeek-R1 through a paid API. This project must run on free
Colab with no paid key, so the generator is pluggable:
  * "hf"      - a small open instruction model run locally (default: Qwen2.5-1.5B-Instruct)
  * "openai"  - any OpenAI-compatible endpoint you already have a key for
Both produce the same JSON contract, so the rest of the pipeline does not change.
"""
import json, re
from .schema import Demand, FIELDS
from .validate import validate

ROLE = ("أنت محلل طلبات سياحية. مهمتك تحوّل طلب سائح مكتوب بالعامية أو بالفصحى "
        "إلى JSON منظم عن المعالم السياحية، وما تكتبش أي كلام تاني.")

TASK = ("اقرأ طلب السائح واستخرج الحقول دي بس. أي حقل مش مذكور في الطلب خليه null "
        "(مهم: ما تحولش \"مش مذكور\" إلى 0 أو إلى قيمة افتراضية).")

FIELD_SPEC = """الحقول المسموحة:
D: اسم المدينة كما هو مكتوب في الطلب (نص عربي) أو null
L: أقل درجة أهمية مقبولة، رقم من 1 (الأهم) إلى 3، أو null
P: أقصى ميزانية للتذكرة بالجنيه (رقم صحيح)، أو null
O: الشعبية على الإنترنت، واحدة من high/medium/low أو null
T: شعبية الزيارة (زحمة/هادي)، واحدة من high/medium/low أو null
S: الرضا/التقييمات، واحدة من high/medium/low أو null
A: الفئة العمرية أو مع مين رايح: kids/teens/adults/seniors/family أو null
G: النوع: male/female/mixed أو null
قواعد: P دايمًا حد أقصى (مش حد أدنى). L دايمًا أقل درجة مقبولة (مش مساوية)."""

EXAMPLE_IN = "عايز أروح الأقصر أشوف حاجة تاريخية مشهورة، ميزانيتي ٣٠٠ جنيه ومعايا عيال"
EXAMPLE_OUT = {"D": "الأقصر", "L": 1, "P": 300, "O": "high", "T": None, "S": None, "A": "kids", "G": None}

def build_messages(query):
    """The four prompt parts: role, task, field specification, example guidance."""
    return [
        {"role": "system", "content": ROLE + "\n\n" + TASK + "\n\n" + FIELD_SPEC},
        {"role": "user", "content": EXAMPLE_IN},
        {"role": "assistant", "content": json.dumps(EXAMPLE_OUT, ensure_ascii=False)},
        {"role": "user", "content": query + "\n\nرجّع JSON بس."},
    ]

def parse_json(text):
    """Take the first JSON object out of a model answer, tolerating code fences."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None

class HFGenerator:
    """Small open model, CPU or GPU, no API key."""
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=160):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32 if not torch.cuda.is_available() else torch.float16)
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, messages):
        import torch
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

class OpenAICompatGenerator:
    def __init__(self, base_url, model, api_key="none"):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def __call__(self, messages):
        r = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0)
        return r.choices[0].message.content

class LLMExtractor:
    def __init__(self, generator, cities=None):
        self.gen = generator
        self.cities = cities

    def parse(self, query, regenerate=True):
        raw = self.gen(build_messages(query))
        obj = parse_json(raw) or {}
        d = Demand(query=query, source="llm")
        for f in FIELDS:
            setattr(d, f, obj.get(f))
        def regen(q, prev, issues):
            msgs = build_messages(q) + [
                {"role": "assistant", "content": json.dumps(prev.to_dict(), ensure_ascii=False)},
                {"role": "user", "content": "المخرجات دي فيها مشاكل: " + ", ".join(issues) +
                 ". صحّحها ورجّع JSON بس بنفس الحقول."}]
            obj2 = parse_json(self.gen(msgs)) or {}
            d2 = Demand(query=q, source="llm")
            for f in FIELDS:
                setattr(d2, f, obj2.get(f))
            return d2
        return validate(d, self.cities, regenerate=regen if regenerate else None)

class MockGenerator:
    """Test double: returns a broken record first, a correct one after the correction prompt."""
    def __init__(self):
        self.calls = 0
    def __call__(self, messages):
        self.calls += 1
        if self.calls == 1:
            return '{"D": "القاهرة", "L": "5A", "P": "مش غالي", "O": "مشهور", "T": null, "S": null, "A": null, "G": null}'
        return '{"D": "القاهرة", "L": 1, "P": 250, "O": "high", "T": null, "S": null, "A": null, "G": null}'
