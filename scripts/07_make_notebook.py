"""Generate TravelMate.ipynb (Colab-ready) from a plain list of cells."""
import json, os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None,
                     "outputs": [], "source": s.splitlines(keepends=True)}

cells = [
md("""# TravelMate — مشروع NLP على ورقة 2026

**خط السير:** طلب عربي حر → استخراج ٨ حقول → تحقق وتصحيح → KB → فلترة قيود صارمة →
مطابقة على الأبعاد المذكورة بس → ترتيب بأوزان → شرح.

**التشغيل في Colab:** خلية ١ تركّب المكتبات، خلية ٢ ترفع `travelmate.zip` (اللي جاي مع المشروع)، والباقي بيشتغل لوحده.
"""),
code("""!pip -q install fastembed 2>/dev/null
print("done")"""),
code("""import os, sys, zipfile
from google.colab import files
print("ارفع travelmate.zip")
up = files.upload()
name = list(up)[0]
with zipfile.ZipFile(name) as z:
    z.extractall("/content")
root = "/content/travelmate"
sys.path.insert(0, root)
os.chdir(root)
print(sorted(os.listdir(root)))"""),
md("## ١) تجربة سريعة: من الكلام للاقتراحات"),
code("""from travelmate.pipeline import TravelMate
tm = TravelMate()
for q in ["متحف مشهور في القاهرة ميزانيتي ٣٠٠ جنيه",
          "معايا عيال وعايز حاجة في القاهرة",
          "عايز مكان هادي في أسوان"]:
    r = tm.recommend(q, k=3)
    print("\\nQ:", q)
    print("demand:", {k: v for k, v in r["demand"].items() if v and k in "DLPOTSAG"})
    for x in r["results"]:
        print(f"  {x['score']:.3f}  {x['explanation']}")"""),
md("## ٢) الأرقام: ablation + مقارنة الاسترجاع\nكل رقم هنا بيتحسب من تشغيل فعلي على split الاختبار."),
code("""!python scripts/05_run_ablation.py"""),
code("""!python scripts/06_retrieval_compare.py"""),
md("""## ٣) إيه اللي بيحصل في كل خطوة

| خطوة | الكود | قسم الورقة |
|---|---|---|
| استخراج ٨ حقول (null لو مش مذكور) | `extract_rules.py` / `extract_llm.py` | 2.1.1–2.1.2 |
| تحقق وتصحيح | `validate.py` | 2.1.3 |
| KB + فلترة القيود الصارمة | `kb.py`, `scoring.hard_filter` | 2.2–2.4.1 |
| مطابقة ناعمة على الأبعاد المذكورة | `scoring.dimension_scores` | 2.4.2 |
| أوزان + ترتيب | `scoring.score`, `pipeline.recommend` | 2.4.3–2.4.4 |
| **التحسين:** بُعد دلالي عربي + أوزان مضبوطة | `retrieval.py`, `scripts_util.tune_weights` | خارج الورقة (البونص) |
"""),
code("""# مسار الـLLM (اختياري، موديل مفتوح محلي — من غير أي API مدفوع)
# from travelmate.extract_llm import LLMExtractor, HFGenerator
# ex = LLMExtractor(HFGenerator("Qwen/Qwen2.5-1.5B-Instruct"), cities=tm.cities)
# d = ex.parse("عايز حاجة تاريخية في الأقصر معايا عيال")
# print(d.to_dict())
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
      "language_info": {"name": "python"}, "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(os.path.join(BASE, "TravelMate.ipynb"), "w"), ensure_ascii=False, indent=1)
print("notebook written:", len(cells), "cells")
