# ورقة عمل دراسة الحالة — أطر اتخاذ القرار المبني على البيانات (Decision Frameworks Case Study)

## خلفية دراسة الحالة
أمام لجنة المنتج والبيانات ميزانية تطوير ربع سنوية تكفي لتنفيذ مبادرة أو مبادرتين فقط من أصل 3 مقترحات:
1. **`Guided Onboarding Checklist`** (تكلفة `45,000 SAR`، باب قابل للعكس `Two-Way Door`).
2. **`Annual Contract Pricing Overhaul`** (تكلفة `120,000 SAR`، قرار هيكلي صعب التراجع `One-Way Door`، ثقة `55%`).
3. **`Automated Invoice Pre-Expiry Alert`** (تكلفة `18,000 SAR`، جهد أسبوعين فقط، ثقة `90%`).

---

## المطلوب تحليله وتعبئته في الورقة

### 1. جدول التقييم الكمي (RICE + Expected Value + Reversibility)
شغّل [`examples/decision_scoring_matrix.py`](examples/decision_scoring_matrix.py) ثم سجّل النتائج:

| المبادرة | درجة `RICE` | صافي القيمة المتوقعة (`EV Net SAR`) | مضاعف العائد (`ROI`) | بوابة الحوكمة |
| :--- | :---: | :---: | :---: | :--- |
| `Guided Onboarding Checklist` | `______` | `______` | `______` | `FAST_PILOT` |
| `Automated Invoice Pre-Expiry Alert` | `______` | `______` | `______` | `FAST_PILOT` |
| `Annual Contract Pricing Overhaul` | `______` | `______` | `______` | `PRE_MORTEM_REQUIRED` |

---

### 2. تحليل ما قبل الفشل (`Pre-Mortem`) للقرار صعب التراجع (`One-Way Door`)
لماذا تتطلب مبادرة **`Annual Contract Pricing Overhaul`** فحص `Pre-Mortem` قبل الإقرار رغم ضخامة أقصى عائد محتمل لها (`500,000 SAR`)؟
- **السيناريو الأسوأ (`Worst Case`):** `______` (احتمال `30%`).
- **إجراء التخفيف (`Mitigation` قبل الإقرار):** إطلاق اختبار تسعير محصور على شريحة عملاء جدد بنسبة `10%` لمدة 4 أسابيع قبل التعميم على جميع العقود.

---

[⬅️ العودة إلى صفحة المحطة](README.md)
