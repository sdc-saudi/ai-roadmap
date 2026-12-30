# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | سلامة التعلّم العميق وبطاقات النماذج (`FGSM / PGD` و`SafeTensors` و`PDPL`)

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Level 4: Professional`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** تشغيل مقيّم المتانة التنافسية (`FGSM` و`PGD` و`OOD AUROC` و`ECE`) وتدقيق حزم `ModelCard` بصيغة `YAML / JSON` عبر البوابات الخمس (`SafeTensors` و`SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`)، وتعبئة ورقة العمل غير المحلولة [`worksheet.md`](worksheet.md)، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_dl_safety_model_cards_checkpoint.py`](tests/test_dl_safety_model_cards_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **مقيّم `PyTorch` الحقيقي (`FGSM / PGD`)** | تطابق معيار $L_\infty \le \epsilon + 10^{-5}$ وهبوط الدقة التنافسية مع تفوق `PGD` شدةً على `FGSM` | تنفيذ تدرجات المدخلات الفعلية لا أرقام محاكاة عشوائية |
| **كشف `OOD` والمعايرة و`SafeTensors`** | `ood_entropy_auroc > 0.70` + `calibration_ece < 0.20` + تطابق تحميل `SafeTensors == 0.0` | صحة معادلات الإنتروبيا $H(p)$ و`ECE` وحفظ الأوزان الآمن |
| **حظر أوزان `pickle` (`.pt / .pkl`)** | رفض فوري (`exit_code == 1`) ورمز مانع `G3_PICKLE_OR_NON_SAFETENSORS_FILE` | منع ثغرات التنفيذ التعسفي عند تحميل النماذج في خطوط الإنتاج |
| **رموز خروج الطرفية الثلاثة (`0 / 1 / 2`)** | `v1.0 -> 1 (REJECTED)` و`v1.1 -> 2 (CONDITIONAL)` و`v1.2 -> 0 (APPROVED)` | حتمية قرار بوابة الإطلاق وقابليتها للربط المباشر بمسارات `CI/CD` |
| **الامتثال التنظيمي ونظافة ورقة العمل** | فحص `SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF` + خلو `worksheet.md` من الحلول المسبقة وعدم وجود `notebook.ipynb` | الالتزام التام بصيغة `case_study_worksheet` ومعايير الحوكمة |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — تشغيل مقيّم المتانة التنافسية والمعايرة في `PyTorch` (10 دقائق)
شغّل [`examples/model_card_auditor.py`](examples/model_card_auditor.py) بخيار `--run-eval` وسجّل القيم الفعلية في القسم 2 من [`worksheet.md`](worksheet.md)، مع تفسير سبب تفوق هجوم `PGD` متعدد الخطوات على `FGSM` في إسقاط دقة النموذج.

### المهمة 2 — تدقيق الحزم الثلاث واستكمال ورقة العمل غير المحلولة (15 دقيقة)
نفّذ مدقّق الطرفية على الملفات الثلاثة داخل `examples/artifacts/`:
1. استخرج جميع رموز الموانع (`G1..G5`) في `dl_release_v1_0_rejected.yaml` بما فيها حظر ملف `.pt` ومخالفات `SDAIA / PDPL`.
2. فسّر لماذا تُصدر الحزمة `dl_release_v1_1_conditional.json` رمز الخروج `2` (`CONDITIONAL`) رغم اجتياز جميع الموانع الصارمة، ومتى تنتقل إلى `0` (`APPROVED`) كما في `dl_release_v1_2_approved.yaml`.
3. أكمل جميع الجداول الفارغة وخانات التوقيع في [`worksheet.md`](worksheet.md).

### المهمة 3 — التحقق الآلي عبر `pytest` (10 دقائق)
نفّذ الأمر التالي من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بنسبة `100%`:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_dl_safety_model_cards_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] تشغيل مقيّم `FGSM / PGD / Gaussian / OOD / ECE` وفحص بصمة `SafeTensors` بنجاح.
- [ ] التحقق من رموز الخروج `0` و`1` و`2` على حزم `YAML / JSON` الثلاث.
- [ ] استكمال [`worksheet.md`](worksheet.md) واجتياز [`tests/test_dl_safety_model_cards_checkpoint.py`](tests/test_dl_safety_model_cards_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 20: مشروع بحثي قابل لإعادة الإنتاج**](../20-reproducible-research-project/README.md).

[العودة إلى صفحة المحطة 19](README.md)
