# TravelMate — توصية أماكن سياحية مصرية من نص عربي حر

مشروع كورس NLP (DS411). المستخدم يكتب طلبه بالعامية، النظام يستخرج تفضيلاته،
يفلتر الأماكن بقيود صارمة، يطابق التفضيلات الناعمة، ويرتّب النتائج ويشرح كل اختيار.

التنفيذ ماشي على ورقة ٢٠٢٦:

> Wu, L.; Liu, Y.; Su, Y. *From Tourists' Open-Ended Requests to Personalized Attraction
> Recommendation: Semantic Parsing and Attraction Knowledge Matching.*
> ISPRS Int. J. Geo-Inf. 2026, 15, 556. https://doi.org/10.3390/ijgi15120556

وفوقها تحسينان (البونص المزدوج): بُعد دلالي عربي (BM25 + dense) وضبط أوزان الأبعاد على dev.

## التشغيل

```bash
pip install -r requirements.txt
python3 scripts/02_fetch.py cities wd desc pv   # بيانات من OSM / Wikidata / ويكيبيديا
python3 scripts/03_build_kb.py                  # يبني data/kb.json
python3 scripts/04_make_queries.py              # استعلامات التقييم
python3 scripts/05_run_ablation.py              # الـablation + results.json
```

أو افتح `TravelMate.ipynb` في Google Colab (مجاني، CPU كفاية).

## مثال

```python
from travelmate.pipeline import TravelMate
tm = TravelMate()
for r in tm.recommend("متحف مشهور في القاهرة ميزانيتي ٣٠٠ جنيه", k=3)["results"]:
    print(round(r["score"], 3), r["explanation"])
```

## الواجهة (GUI)

واجهة ويب صفحة واحدة، عربي من اليمين للشمال، بتشتغل من نفس الريبو من غير أي خدمة خارجية:

```bash
python3 app/server.py              # بعدها افتح http://127.0.0.1:8000
python3 app/server.py --port 8080  # لو البورت مشغول
```

في Google Colab:

```python
!python3 app/server.py --port 8000 &
from google.colab.output import eval_js
print(eval_js("google.colab.kernel.proxyPort(8000)"))
```

الصفحة بتعرض ثلاث حاجات بالترتيب:

1. **اللي فهمناه من كلامك** — الحقول الثمانية، وأي حقل مش مذكور مكتوب جنبه «مذكرتوش» (مش صفر).
2. **قبل الترتيب: شيلنا الأماكن اللي مش مناسبة** — كل شرط وعدد الأماكن اللي شالها، وبعده عدد الأماكن الفاضلة.
3. **أماكن نقترحها عليك** — مرتبة، وكل مكان معاه سبب مبني على أرقام حقيقية (المسافة، الدرجة، المشاهدات، نسبة التشابه).

الشكل: ![واجهة الموبايل](docs/واجهة-الموبايل.png)

الواجهة بتستخدم نفس `travelmate/` بالحرف، مفيش أي منطق توصية مكتوب جواها.

## خريطة المشروع على محاضرات DS411

| في المشروع | المحاضرة |
|---|---|
| tokenization → normalization → stemming → stop words | محاضرة ٤: Boolean Retrieval & Inverted Index |
| inverted index (dictionary + postings) داخل `retrieval.BM25` | محاضرة ٤ |
| ranked retrieval + tf-idf + cosine (class `TFIDFCosine`) | محاضرة ٥: Ranked Retrieval & VSM |
| content-based filtering (بروفايل مكان + بروفايل مستخدم + cosine) | محاضرة Recommender Systems |
| P@5 / Recall@5 / NDCG@5 وdev–test split | محاضرة ٤ + محاضرة Text Classification (split) |
| استخراج ٨ حقول + تحقق وتصحيح | ورقة Wu, Liu & Su 2026 (مش من المحاضرات) |
| بُعد دلالي عربي + ضبط أوزان | التحسين بتاعنا (البونص) |


## الملفات

| ملف | إيه فيه |
|---|---|
| `travelmate/schema.py` | الـ٨ حقول بتاعة الورقة (2.1.1) والقيم المسموحة |
| `travelmate/extract_rules.py` | استخراج حتمي من العربية (baseline) |
| `travelmate/extract_llm.py` | نفس العقد بس بـprompt رباعي + موديل مفتوح محلي |
| `travelmate/validate.py` | التحقق والتصحيح (2.1.3) |
| `travelmate/retrieval.py` | BM25 مكتوب من الصفر + dense (MiniLM) + دمج alpha |
| `travelmate/scoring.py` | الفلترة الصارمة (2.4.1) والمطابقة الناعمة (2.4.2) وأوزان AHP (2.4.3) |
| `travelmate/pipeline.py` | من الطلب للترتيب والشرح |
| `travelmate/evaluate.py` | P@5، NDCG@5، SDA |
| `app/server.py` + `app/index.html` | الواجهة: خادم صغير بمكتبة بايثون القياسية + صفحة واحدة |

## البيانات

كلها مفتوحة ومولّدة بسكربتات (`scripts/02_fetch.py`)، مش مكتوبة بإيد:

* **OSM مصر** (Overpass): المعالم، والمدن كمرجع جغرافي.
* **Wikidata**: عدد اللغات اللي بتغطي المكان، تصنيف التراث.
* **ويكيبيديا العربية**: وصف عربي لكل مكان.
* **Wikimedia pageviews**: مشاهدات شهرية حقيقية ٢٠٢٥ (بُعد الشعبية).

## حدود معروفة (مذكورة في التقرير)

* تصنيف A الصيني مش موجود في مصر → بديل: درجة أهمية (tier) من التراث/عدد اللغات.
* مفيش تقييمات منصات مفتوحة لمصر → حقول الرضا/السن/النوع بتتسجل null وبتتخطى في المطابقة.
* أسعار التذاكر شبه معدومة في OSM → السعر مسجل لما يتوفر، وغير المتوفر مايحجبش المكان.
