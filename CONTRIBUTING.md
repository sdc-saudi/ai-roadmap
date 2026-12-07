[🏠 الرئيسية](README.md) · [🚀 ابدأ هنا](START-HERE.md) · [📜 ميثاق المجتمع](CODE_OF_CONDUCT.md)

---

# دليل المساهمة — Contributing to SDC AI Roadmap

نرحب بمساهمات أعضاء **لجنة الذكاء الاصطناعي** وأعضاء **المجتمع السعودي للمطورين (SDC)** في إثراء المحتوى، تحسين الأمثلة، إصلاح الروابط، وإضافة التمارين والشروح!

---

## 1. مصدر الحقيقة الموحد (`curriculum.yaml`)

يُدار هيكل المسارات والمحطات والمشاريع والشهادات مركزيّاً عبر ملف [`curriculum.yaml`](curriculum.yaml):
- لتحديث اسم محطة، إضافة رابط مرجعي، تغيير حالة محطة من `planned` إلى `ready`، أو توثيق شهادة؛ عدّل [`curriculum.yaml`](curriculum.yaml) أولاً.
- **لا تعدّل الملفات المولّدة آلياً يدوياً** (`PROGRESS-TRACKER.md`، `CERTIFICATIONS.md`، `00-station-zero/README.md`، `tracks/*/README.md`)؛ بدلاً من ذلك شغّل:

```bash
python3 scripts/sync_indexes.py
```

---

## 2. معايير إنشاء أو تحديث محطة

استخدم القوالب القياسية في مجلد [`templates/`](templates/) دائماً:

| الملف المطلوب | القالب المرجعي | متى يكون إلزامياً؟ |
| :--- | :--- | :--- |
| `README.md` | [`templates/station-readme-template.md`](templates/station-readme-template.md) | جميع المحطات |
| `notebook.ipynb` | [`templates/notebook-template.ipynb`](templates/notebook-template.ipynb) | كل محطة بصيغة `colab_notebook` |
| `examples/` | أمثلة `.py` نظيفة وموثقة | جميع المحطات البرمجية |
| `assignment.md` | [`templates/assignment-template.md`](templates/assignment-template.md) | جميع المحطات |
| `project/README.md` | [`templates/project-readme-template.md`](templates/project-readme-template.md) | جميع مشاريع المستويات (32 مشروعاً) |

### قواعد الجودة والتحرير
1. **اللغة والأسلوب:**
   - شرح عربي رصين وسلس ومباشر بعيداً عن الحشو والترجمة الحرفية الركيكة.
   - إبقاء المصطلحات التقنية القياسية وعناوين المحطات والأكواد باللغة الإنجليزية (مثلاً: `Embeddings`، `RAG`، `Overfitting`، `Prompt Injection`).
2. **الخطاب العام الموجّه للجميع (`Public Community Tone`):**
   - كتابة جميع صفحات المتعلمين بصيغة موجهة لكافة أعضاء المجتمع وبأسلوب موضوعي واضح (تجنّب الملاحظات الداخلية أو مراحل البناء أو إشارات التحويل من ملفات سابقة في صفحات التعلم).
3. **صلاحية Google Colab المجاني:**
   - يبدأ كل Notebook بخلية إعداد تتحقق من البيئة وتعمل على الطبقة المجانية (CPU أو T4 GPU).
   - أي مثال يعتمد على API مدفوع يجب أن يوفر وضع **Offline / Mock Demo** مجاني يعمل فوراً دون مفاتيح.
   - يُمنع وضع أي مفاتيح أو كلمات مرور حقيقية داخل الكود أو مخرجات الخلايا.
4. **المصادر المنتقاة:**
   - حافظ على الروابط المرجعية المعتمدة، وأضف 2–4 مصادر دقيقة خاصة بموضوع المحطة (توثيق رسمي، ورقة بحثية، أو درس تطبيقي محدد).

---

## 3. خطوات إرسال مساهمة (Pull Request)

1. اعمل **Fork** للمستودع وأنشئ فرعاً واضح الاسم مثل `feat/station-zero-python` أو `fix/track-01-typo`.
2. طبّق التعديلات المطلوبة وفق القوالب.
3. إذا عدّلت [`curriculum.yaml`](curriculum.yaml)، أعد توليد الفهارس:
   ```bash
   python3 scripts/sync_indexes.py
   ```
4. شغّل فحص الجودة الكامل وتأكد من نجاحه بنسبة 100%:
   ```bash
   python3 scripts/sync_indexes.py --check
   python3 scripts/validate_repo.py
   ```
5. افتح Pull Request باستخدام القالب التلقائي واشرح ما أضفته أو عدّلته بوضوح.

---

شكراً لمساهمتك في بناء مرجع عربي احترافي ومجاني في الذكاء الاصطناعي! 🌱
