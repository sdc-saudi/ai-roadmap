[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [🎓 الشهادات](../../../../CERTIFICATIONS.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)

---

# مشروع المستوى المتقدم — `Monitoring and drift alerts` | نظام مراقبة وتنبيهات انحراف النماذج

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المستوى:** المتقدم (`Advanced`)  
> **الشهادة المقترحة بعد الإنجاز:** [Microsoft AI-300 / Databricks Certified ML Associate](https://www.databricks.com/learn/certification/machine-learning-associate) *(راجع [`CERTIFICATIONS.md`](../../../../CERTIFICATIONS.md))*

---

## 1. فكرة المشروع وسيناريو الواقع

نشر النموذج بنجاح عبر `CI/CD` هو البداية فقط؛ ففي بيئة التشغيل الحية تتغيّر أنماط العملاء، وقد تتعطل وظائف تغذية الخصائص أو ترتفع تكاليف استدلال النماذج اللغوية (`LLM`) بصمت.  
يبني هذا المشروع **نظام مراقبة وتنبيهات متكاملاً (`Monitoring & Drift Alerting System`)** يربط مخزن الخصائص وفحص حداثة البيانات (`TTL`) بمحرك كشف الانحراف (`PSI + KS + Prediction Drift`) وحماية السجلات من تسرب الأسرار، ثم يطلق تنبيهات متدرجة ويضع مهمة إعادة التدريب في طابور المهام (`DAG`) تلقائياً عند تجاوز العتبات.

---

## 2. المعمارية المقترحة (Architecture)

```mermaid
flowchart LR
    FS["SQLite Feature Store<br/>فحص حداثة الخصائص TTL"] --> MON["Drift Monitor<br/>حساب PSI و KS والانحراف"]
    PROD["Production Inference Stream"] --> MON
    MON --> RED["Secret & PII Log Redactor"]
    RED --> RULE{"Alert Severity?"}
    RULE -- "HEALTHY" --> OK["Log Telemetry & Metrics"]
    RULE -- "WARNING" --> WRN["Slack / Ticket Alert"]
    RULE -- "CRITICAL" --> DAG["Page On-Call + Enqueue Retraining DAG"]
```

---

## 3. المتطلبات الأساسية (Core Requirements)

1. **فحص جودة وحداثة الخصائص:** استعلام الخصائص الحية من `SQLite` مع كشف انتهاء `TTL` قبل إرسال التنبيهات.
2. **كشف الانحراف الإحصائي:** حساب `PSI` و`KS` للخصائص والتنبؤات مع تصنيف الخطورة (`HEALTHY` و`WARNING` و`CRITICAL`).
3. **تنبيهات منقّحة من الأسرار:** توليد حمولة حادث `JSON` خالية تماماً من المفاتيح والأسرار (`Secret Redaction`).
4. **أتمتة إعادة التدريب:** تحفيز مسار `Retraining DAG` تلقائياً عند ثبوت الانحراف الحرج.

---

## 4. ملفات البداية (`starter/`)

يوفر مجلد [`starter/`](starter/) نقطة بداية نظيفة وقابلة للتشغيل الفوري:
- [`starter/README.md`](starter/README.md) — دليل التشغيل وخطوات التطوير.
- [`starter/drift_alert_service.py`](starter/drift_alert_service.py) — نواة خدمة المراقبة وفحص الحداثة وتوليد التنبيهات وتحفيز إعادة التدريب.

---

## 5. معيار التقييم الذاتي (100-Point Rubric)

| المعيار | الوزن | الوصف |
| :--- | :---: | :--- |
| **دقة كشف الانحراف (`PSI / KS / Prediction`)** | 30% | تمييز الحالات المستقرة عن الحرجة دون أخطاء حسابية |
| **فحص مخزن الخصائص و`TTL`** | 25% | كشف الخصائص المتقادمة ومنع التسرب الزمني |
| **أتمتة التنبيهات والربط مع مسار `DAG`** | 25% | تدرج التنبيهات وإدراج مهام إعادة التدريب تلقائياً |
| **الأمان وتنقيح السجلات والتوثيق** | 20% | `0` أسرار مسربة في السجلات + `README` واختبارات واضحة |

---

## 6. قائمة تسليم المشروع وبناء معرض الأعمال (Portfolio)

- [ ] رفع المشروع على GitHub مع أمثلة مخرجات لمحاكاة نافذة مستقرة ونافذة منحرفة.
- [ ] اجتياز كافة نقاط التقييم الذاتي (≥ 80/100).
- [ ] تحديث التقدم في [`PROGRESS-TRACKER.md`](../../../../PROGRESS-TRACKER.md) قبل الانتقال إلى [المستوى المحترف](../../level-4-professional/README.md).

---

[🗺️ فهرس المسار](../../README.md) · [📚 المستوى المتقدم](../README.md) · [المستوى التالي ➡️](../../level-4-professional/README.md)
