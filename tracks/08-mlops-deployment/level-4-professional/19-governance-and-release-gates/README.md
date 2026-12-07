[⬅️ المحطة السابقة](../18-cost-and-performance-optimization/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../20-production-ml-platform-project/README.md)

---

# المحطة 19 — `Governance and release gates` | الحوكمة وبوابات الإطلاق الإنتاجي

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الصيغة** | ورقة عمل ودراسة حالة (`Case Study Worksheet`) |
| **الوقت المتوقع** | 45 دقيقة (قراءة + تحليل حالة + تدقيق آلي) |
| **المتطلب السابق** | [المحطة 18 — تحسين التكلفة والأداء](../18-cost-and-performance-optimization/README.md) |
| **ملف التطبيق** | [`worksheet.md`](worksheet.md) · [`examples/release_gate_auditor.py`](examples/release_gate_auditor.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

الإطلاق الإنتاجي الآمن لا يعتمد على انطباع شخصي أو اجتياز دقة الاختبار فقط؛ بل يمر عبر **بوابات إطلاق ملزمة (`Release Gates`)** ومراجعة **مجلس استشاري للتغيير (`Change Advisory Board — CAB`)** تتحقق آلياً من خمسة محاور: ثبات الدقة دون تراجع، توثيق خط أساس الانحراف، نظافة الفحص الأمني للأسرار والثغرات، إثبات نجاح تمرين التراجع ضمن هدف زمن الاستعادة (`RTO`)، والامتثال لسقف الميزانية (`FinOps`).

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. صياغة **ميثاق بوابات الإطلاق (`Production Release Gates`)** عبر المحاور الخمسة (الجودة، الانحراف، الأمن، الاعتمادية، والتكلفة).
2. تقييم مرشحي إطلاق متنافسين (`v4.2-rc1` غير مكتمل الضوابط مقابل `v4.3-rc2` مستوفٍ للبوابات) وإصدار قرار موثّق (`APPROVED` أو `BLOCKED`).
3. ربط التوقيع التنفيذي لمجلس التغيير (`CAB Sign-off`) بأدلة رقمية قابلة للتدقيق والمراجعة (`Audit Trail`).
4. استكمال دراسة الحالة العملية في [`worksheet.md`](worksheet.md) والتحقق منها بالمدقق البرمجي.

---

## 3. الشرح المفاهيمي والتقني المركز

### بوابات الإطلاق الخمس قبل الترقية للإنتاج (`MLOps Release Gate`)

```mermaid
flowchart LR
    CAND["Release Candidate<br/>(Model + Config + Report)"] --> G1["1. Accuracy Gate<br/>F1 >= Prod - 0.005"]
    G1 --> G2["2. Drift Baseline<br/>PSI <= 0.10"]
    G2 --> G3["3. Security Scan<br/>0 Secrets & 0 Critical CVEs"]
    G3 --> G4["4. Rollback Drill<br/>RTO <= 60s"]
    G4 --> G5["5. FinOps Sign-Off<br/>$/1M <= Budget Cap"]
    G5 --> DEC{"All 5 Gates Passed?"}
    DEC -- "No" --> BLK["BLOCKED (Fix Blockers)"]
    DEC -- "Yes" --> CAB["CAB Sign-Off -> APPROVED"]
```

### مصفوفة بوابات الإطلاق والمسؤوليات

| البوابة | الشرط القياسي | المالك المسؤول |
| :--- | :--- | :--- |
| **1. جودة النموذج (`Accuracy Regression`)** | `candidate_f1 >= prod_f1 - 0.005` على مجموعة تقييم ذهبية | ML Modeling Lead |
| **2. خط أساس الانحراف (`Drift Baseline`)** | تسجيل توزيع المرجع وتجاوز فحص التمهيد `baseline_psi <= 0.10` | MLOps Monitoring |
| **3. الأمن والأسرار (`Security & Secrets`)** | صفر ثغرات حرجة وصفر أسرار مكشوفة في الحاوية والكود | AppSec / DevSecOps |
| **4. تمرين التراجع (`Rollback Drill`)** | اجتياز تمرين التراجع الآلي خلال `rto_s <= 60` ثانية | SRE / Platform |
| **5. التكلفة (`FinOps Sign-off`)** | استيفاء سقف `cost_per_1m <= budget_cap_usd` | FinOps + ML Lead |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| تجاوز بوابة الأمن أو تمرين التراجع بدعوى الاستعجال (`Hotfix Exception`) | إطلاق نسخة متعذرة التراجع أو معرضة للاختراق | أتمتة دالة `audit_release_candidate()` في مسار النشر لمنع الترقية اليدوية غير الموثقة |
| الاكتفاء بتقييم الدقة دون فحص `FinOps` عند تبديل بنية النموذج | مضاعفة فاتورة الحوسبة السحابية فور فتح المرور الكامل | اشتراط توقيع سقف التكلفة ضمن بوابة الإطلاق قبل الترقية |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Machine Learning in Production (41 videos)](https://www.deeplearning.ai/courses/machine-learning-in-production) — إدارة مخاطر النشر وتدقيق جودة البيانات والنماذج قبل الإنتاج.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — تطبيق اختبارات القبول وبوابات التحقق المؤسسية في أنظمة التعلم الآلي.

### ب) مصادر إضافية مختارة
- [NIST — AI Risk Management Framework (AI RMF)](https://www.nist.gov/itl/ai-risk-management-framework) — الإطار المرجعي لحوكمة مخاطر الذكاء الاصطناعي وضوابط الإطلاق.
- [Google Research — The ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) — معيار قياس جاهزية أنظمة التعلّم الآلي عبر اختبارات البيانات والنموذج والبنية التحتية.


### ج) شروحات فيديو مختارة (YouTube)
- [IBM Technology — Building Trustworthy AI: Avoid Model Drift](https://www.youtube.com/watch?v=4gC3oueK9Gc) *(EN)* — *بوابات الحوكمة وفحوصات الاعتماد قبل الإطلاق الرسمي.*
- [IBM Technology — What is MLOps?](https://www.youtube.com/watch?v=OejCJL2EC3k) *(EN)* — *حوكمة دورة حياة النماذج وتوثيق قرارات الترقية والإيقاف.*

---

## 5. التطبيق العملي (`worksheet.md` + `examples/`)

1. استعرض دراسة الحالة التنفيذية في [`worksheet.md`](worksheet.md) واستكمل حقول التشخيص وجدول البوابات وتوصية مجلس التغيير (`CAB`).
2. شغّل مدقق بوابات الإطلاق لمقارنة المرشح غير الجاهز (`v4.2-rc1`) بالمرشح الجاهز (`v4.3-rc2`):
   ```bash
   python3 examples/release_gate_auditor.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة بوابة موافقة البطاقة النموذجية (`Model Card`) وتدقيق مرشح جديد (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم البوابات الخمس الإلزامية قبل أي ترقية إلى بيئة الإنتاج.
- [ ] التمييز بين الإخفاقات الحاجبة للإطلاق (`Blockers`) والمبررات المقبولة في مراجعة `CAB`.
- [ ] استكمال [`worksheet.md`](worksheet.md) وتشغيل [`examples/release_gate_auditor.py`](examples/release_gate_auditor.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../18-cost-and-performance-optimization/README.md) · [🗺️ فهرس المسار](../../README.md) · [📚 المستوى المحترف](../README.md) · [المحطة التالية ➡️](../20-production-ml-platform-project/README.md)
