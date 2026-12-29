[المحطة السابقة: التقديم القابل للتوسع والتوسع التلقائي](../16-scalable-serving-and-autoscaling/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تحسين التكلفة والأداء](../18-cost-and-performance-optimization/README.md)

# المحطة 17 — الاعتمادية والتعافي من الكوارث (`Reliability & Disaster Recovery`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/08-mlops-deployment/level-4-professional/17-reliability-and-disaster-recovery/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | النشر وعمليات التعلّم الآلي (`08-mlops-deployment`) — المستوى المحترف (`Professional`) |
| **الصيغة** | دفتر عملي تفاعلي (`Colab Notebook` · `CPU`) + محرك تنبيهات معدل استهلاك ميزانية الأخطاء متعدد النوافذ (`Multi-Window Burn Rate`)، وقالب `PrometheusRule (monitoring.coreos.com/v1)` المدقق عبر `PyYAML` و`Pydantic`، وموجه التحويل متعدد المناطق بقاطع دائرة يعمل بساعة افتراضية (`VirtualClock`)، وتمرين نسخ احتياطي واستعادة فعلي لسجل النماذج في `SQLite` |
| **الوقت الواقعي** | **150 دقيقة** (`25 د` هندسة أهداف مستوى الخدمة `SLO` ومعدل استهلاك ميزانية الأخطاء وتوصية أواخر 2026 + `35 د` بناء وتدقيق قواعد `PrometheusRule` متعددة النوافذ ومنع التنبيهات المتخلفة + `45 د` التحويل متعدد المناطق `Active-Passive / Weighted` وقاطع الدائرة مع التعافي التلقائي عبر `VirtualClock` والنشر الكناري + `45 د` تمرين `sqlite3.Connection.backup()` والتحقق من بصمات `SHA-256` وواجب إثبات البناء `pytest`) |
| **المتطلبات السابقة** | [المحطة 16 — التقديم القابل للتوسع والتوسع التلقائي](../16-scalable-serving-and-autoscaling/README.md) |
| **الحزم الفعلية** | `pyyaml>=6.0`، `pydantic>=2.9`، `numpy>=1.26` |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/reliability_dr_simulator.py`](examples/reliability_dr_simulator.py) · [`examples/k8s/prometheus-slo-rules.yaml`](examples/k8s/prometheus-slo-rules.yaml) · [`assignment.md`](assignment.md) · [`tests/test_reliability_dr_checkpoint.py`](tests/test_reliability_dr_checkpoint.py) |

## المشكلة الهندسية والقرار المعماري

تتعطل خدمات استدلال الذكاء الاصطناعي في الإنتاج عادةً بأحد أسلوبين مكلفين: إما **تنبيهات صاخبة ومتذبذبة** تستنزف فريق التشغيل بسبب ربط الإنذار بنافذة زمنية منفردة تستمر في إطلاق النداء لساعة كاملة بعد حل المشكلة، أو **خطة تعافٍ من الكوارث مكتوبة على الورق فقط** تنكشف ثغراتها عند أول عطل إقليمي أو تلف في قاعدة بيانات سجل النماذج. كما يؤدي تعميم إصدار جديد على `100%` من المستخدمين دفعة واحدة إلى تحويل خلل طفيف في التخصيص أو الأوزان إلى انقطاع شامل.

يبني [`examples/reliability_dr_simulator.py`](examples/reliability_dr_simulator.py) و[`examples/k8s/prometheus-slo-rules.yaml`](examples/k8s/prometheus-slo-rules.yaml) **أربع ركائز اعتمادية حقيقية** تعمل بحتمية كاملة دون أي انتظار زمني (`time.sleep`):

1. **مراقب معدل استهلاك ميزانية الأخطاء متعدد النوافذ (`Multi-Window Multi-Burn-Rate SLO Alerting`):** يطبّق منهجية `Google SRE` بربط نافذة طويلة مع نافذة قصيرة (`1/12` من الطويلة) عبر بوابة `AND`: نداء طوارئ سريع **`PAGE_SEV1`** عند استهلاك `2%` من ميزانية `30` يوماً خلال ساعة (`1h >= 14.4` **و** `5m >= 14.4`)، وتذكرة هندسية **`TICKET_SEV2`** عند استهلاك `5%` خلال `6` ساعات (`6h >= 6.0` **و** `30m >= 6.0`)، مع إثبات رياضي وعملي لإخماد التنبيهات المتخلفة فور زوال العطل، وربط ذلك **بالنشر التدريجي الكناري (`Canary Deployment`)** الذي يمرر نسبة صغيرة من الحركة (`5% -> 25% -> 50% -> 100%`) ويتراجع تلقائياً إلى `0%` عند أول خرق لمعدل الاستهلاك أو الكمون.
2. **قالب `PrometheusRule` حقيقي (`monitoring.coreos.com/v1`) مع مدقق `PyYAML + Pydantic`:** يشحن الملف [`examples/k8s/prometheus-slo-rules.yaml`](examples/k8s/prometheus-slo-rules.yaml) قواعد تسجيل نسب الأخطاء (`rate5m`، `rate30m`، `rate1h`، `rate6h`) وقواعد التنبيه المزدوجة (`MLInferenceErrorBudgetFastBurn` و`MLInferenceErrorBudgetSlowBurn`)، وتدققه الدالة `audit_prometheus_rule_manifest()` لرفض أي تنبيه أحادي النافذة أو خالٍ من وسم الخطورة ورابط دليل التشغيل (`runbook_url`).
3. **موجه التحويل متعدد المناطق وقاطع الدائرة (`MultiRegionFailoverRouter` + `RegionCircuitBreaker`):** يدعم وضعي **النشط والاحتياطي (`Active-Passive`)** والتوزيع **الموزون (`Weighted`)** بين `me-central-1` و`eu-west-1` مع قاطع دائرة ثلاثي الحالات (`CLOSED -> OPEN -> HALF_OPEN -> CLOSED`) مدفوع بساعة قابلة للحقن **`VirtualClock`** لتقييم امتثال **`RTO`** و**`RPO`** وإثبات التعافي التلقائي وعودة الحركة إلى المنطقة الأساسية بعد انقضاء مهلة التهدئة ونجاح فحوصات الجس.
4. **تمرين نسخ احتياطي واستعادة فعلي لسجل النماذج في `SQLite` (`run_sqlite_registry_dr_drill`):** ينفّذ نسخاً حياً عبر **`sqlite3.Connection.backup()`**، ثم يحاكي تلفاً كاملاً لملف قاعدة البيانات الرئيسية، ويعيد بناء السجل من النسخة الاحتياطية مع التحقق عبر `PRAGMA integrity_check` ومطابقة عدد الصفوف (`RPO = 0`) وبصمات **`SHA-256`** لكل ملف أوزان ضد بيان التحقق (`artifact_manifest.json`).

### التوصية الإنتاجية الافتراضية (أواخر 2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (أواخر 2026) | بديل عملي ومتى تختاره | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تنبيهات اتفاقية الخدمة (`SLO`)** | قواعد **`PrometheusRule`** مزدوجة النوافذ (`1h + 5m >= 14.4x` للنداء السريع، و`6h + 30m >= 6.0x` للتذكرة) | نوافذ مزدوجة إضافية (`3d + 6h >= 1.0x`) للخدمات ذات التبليغ البطيء عن التدهور التدريجي | التنبيه على نسبة أخطاء ثابتة أو نافذة طويلة منفردة تواصل إطلاق النداء بعد التعافي |
| **استراتيجية إطلاق النماذج** | **النشر الكناري التدريجي (`Canary Deployment`: `5% -> 25% -> 100%`)** المرتبط ببوابة تراجع تلقائي على `Burn Rate` و`p95` | **النشر الأزرق والأخضر (`Blue-Green`)** عند الحاجة لتبديل فوري كامل مع الاحتفاظ ببيئة جاهزة للعودة | ترقية `100%` مباشرةً على الإنتاج أو انتظار ترقية كناري بجدول زمني أعمى دون فحص المقاييس |
| **التحويل متعدد المناطق (`DR`)** | **نشط-احتياطي دافئ (`Warm Active-Passive`)** مع قاطع دائرة ونسخ متزامن للبيانات الوصفية (`RTO <= 30s`) | **نشط-نشط موزون (`Active-Active Weighted`)** للتطبيقات العالمية ذات الكمون الحساس والميزانية العالية | الاعتماد على نسخ بارد يدوي بلا تمرين استعادة دوري يثبت فعلياً `RTO` و`RPO` |
| **نسخ سجل النماذج والبيانات الوصفية** | نسخ متسق على مستوى المعاملات (`sqlite3.Connection.backup()` أو `pg_basebackup` / لقطات مستمرة) + فحص `SHA-256` للملفات | `Litestream` لبث سجلات `WAL` في `SQLite` لحظياً إلى مخزن الكائنات (`S3`) | نسخ ملف قاعدة البيانات بنسخ ملفات خام (`cp`) أثناء الكتابة مما ينتج نسخة احتياطية تالفة |

> **متى لا تستخدم هذا النمط؟ (`When NOT to Use`)**
> لا تبنِ بنية **نشط-نشط (`Active-Active`) متعددة المناطق لبطاقات `GPU` باهظة الثمن** لأداة داخلية أو خدمة دفعات غير متزامنة (`Offline Batch`) تتحمل توقفاً لمدة `15` إلى `60` دقيقة؛ في هذه الحالات تتضاعف الفاتورة السحابية دون عائد فعلي، ويكفيك الاحتفاظ بنسخ احتياطية مؤتمتة وموثّقة ببصمة `SHA-256` مع قوالب بنية ككود (`IaC`) قابلة لإعادة الإنشاء في منطقة بديلة عند الطوارئ.

---

## الآلية المعمارية والرياضيات الداعمة

```mermaid
flowchart LR
    PROM["PrometheusRule<br/>1h+5m >= 14.4x | 6h+30m >= 6.0x"] --> GATE{"Error Budget<br/>Burn Breach?"}
    GATE -- "Fast Burn (PAGE)" --> CAN["Auto-Rollback Canary<br/>Weight -> 0%"]
    GATE -- "Region Outage" --> CB["VirtualClock Circuit Breaker<br/>CLOSED -> OPEN -> HALF_OPEN"]
    CB --> DR["Failover to eu-west-1<br/>RTO <= 30s & RPO <= 10s"]
    REG["SQLite Model Registry"] -- "sqlite3.backup()" --> BKP["Backup DB + SHA-256 Manifest"]
    BKP -- "Primary Corrupted" --> RST["Verified Restore (RPO=0)"]
```

### المعادلات الحاكمة لمعدل استهلاك ميزانية الأخطاء والنوافذ المزدوجة

1. **تعريف ميزانية الأخطاء ومعدل الاستهلاك (`Burn Rate`):**
   لخدمة تلتزم بهدف توفر $\text{SLO}$ (مثلاً $0.999$) خلال نافذة قياس $W_{\text{SLO}} = 30\text{d} = 720\text{h}$، تكون ميزانية الأخطاء المسموحة $B = 1 - \text{SLO} = 0.001$، ويُحسب معدل استهلاك ميزانية الأخطاء لنسبة خطأ مرصودة $e$ بالصيغة:

$$\text{BR} = \frac{e}{1 - \text{SLO}}, \qquad T_{\text{exhaust}} = \frac{W_{\text{SLO}}}{\text{BR}}$$

2. **اشتقاق عتبتي `Google SRE` القياسيتين (`14.4x` و`6.0x`):**
   إذا أردنا إطلاق نداء طوارئ فوري عند استهلاك حصة $f$ من ميزانية `30` يوماً خلال نافذة طويلة $W_{\text{long}}$، فإن معدل الاستهلاك الحدي هو:

$$\text{BR}_{\text{thresh}} = \frac{f \cdot W_{\text{SLO}}}{W_{\text{long}}} \implies \begin{cases} \text{Fast Page (2\% in 1h):} & \text{BR}_{1\text{h}} = \dfrac{0.02 \times 720}{1} = 14.4 \quad (T_{\text{exhaust}} = 50\text{h}) \\[6pt] \text{Slow Ticket (5\% in 6h):} & \text{BR}_{6\text{h}} = \dfrac{0.05 \times 720}{6} = 6.0 \quad (T_{\text{exhaust}} = 120\text{h}) \end{cases}$$

3. **لماذا تمنع النوافذ المزدوجة (`Long AND Short`) التنبيهات المتخلفة (`Stale Alert Flapping`)؟**
   بافتراض عطل استمر `15` دقيقة بمعدل استهلاك $72\times$ ثم انتهى تماماً، ستبقى النافذة الطويلة `1h` عند متوسط $\frac{15}{60} \times 72 = 18.0\times \ge 14.4$ لمدة `45` دقيقة إضافية بعد الحل. أما بإقرانها بالنافذة القصيرة (`5m = 1/12` من `1h`) عبر الشرط المزدوج:

$$\text{Alert}_{\text{fast}} = \mathbb{I}\!\left[\text{BR}_{1\text{h}} \ge 14.4\right] \land \mathbb{I}\!\left[\text{BR}_{5\text{m}} \ge 14.4\right]$$

فيُخمد الإنذار تلقائياً خلال `5` دقائق فقط فور هبوط $\text{BR}_{5\text{m}} < 14.4$ بدلاً من إيقاظ الفريق بلا داعٍ لمدة `45` دقيقة.

---

## أعطال الإنتاج الشائعة ودليل التشخيص السريع

| العطل الإنتاجي | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. استمرار نداء الطوارئ بعد إصلاح العطل (`Stale Paging`)** | بقاء تنبيه `SEV1` مشتعلاً `45` دقيقة رغم عودة نسبة الأخطاء إلى `0%` | كتابة قاعدة `PrometheusRule` تعتمد على نافذة `1h` منفردة بلا نافذة `5m` مقترنة | إلزام بوابة `AND` بين النافذتين الطويلة والقصيرة والتحقق منها عبر `audit_prometheus_rule_manifest()` |
| **2. تذبذب التحويل بين المناطق (`Failover Flapping`)** | انتقال الحركة عشرات المرات بين `me-central-1` و`eu-west-1` خلال دقائق | عدم وجود مهلة تهدئة ومرحلة `HALF_OPEN` للتحقق من ثبات المنطقة الأساسية قبل استعادتها | تطبيق `RegionCircuitBreaker` بثلاث حالات (`CLOSED / OPEN / HALF_OPEN`) وفحوصات نجاح متتالية |
| **3. اكتشاف تلف النسخة الاحتياطية أثناء كارثة حقيقية** | فشل استعادة سجل النماذج برسالة `database disk image is malformed` | نسخ ملف `SQLite` أثناء الكتابة النشطة دون `sqlite3.Connection.backup()` أو عدم اختبار الاستعادة | أتمتة تمرين `run_sqlite_registry_dr_drill()` مع `PRAGMA integrity_check` ومطابقة `SHA-256` دورياً |
| **4. استمرار إطلاق ميزات جديدة بعد نفاد ميزانية الأخطاء** | تدهور متسارع في توفر المنصة تحت `99.9%` طوال الشهر | غياب ربط آلي بين استهلاك `100%` من ميزانية الأخطاء وتجميد الإطلاقات | تفعيل `release_freeze_recommended` لإيقاف إطلاقات الميزات والتركيز على إصلاح الاعتمادية فقط |
| **5. تعميم إصدار كناري معطوب إلى `100%`** | ارتفاع مفاجئ في أخطاء `5xx` بعد الترقية المجدولة للنموذج | فصل خطوات زيادة وزن الكناري (`5% -> 25% -> 50%`) عن فحص `Burn Rate` والكمون | ربط كل مرحلة كناري بحارس التراجع التلقائي لإعادة الوزن إلى `0%` عند أول خرق |

---

## التطبيق العملي (`Colab` + محلياً)

ينفّذ [`examples/reliability_dr_simulator.py`](examples/reliability_dr_simulator.py) السيناريوهات الأربعة كاملةً بحتمية تامة: يختبر النداء السريع والتذكرة وإخماد التنبيه المتخلف، ويدقق [`examples/k8s/prometheus-slo-rules.yaml`](examples/k8s/prometheus-slo-rules.yaml) عبر `PyYAML` و`Pydantic`، ويحاكي تعطل المنطقة الأساسية وتحويلها ثم تعافيها التلقائي عبر `VirtualClock`، وينفّذ تمرين `sqlite3.Connection.backup()` بعد إتلاف القاعدة الرئيسية.

```bash
# 1. تشغيل مختبر الاعتمادية والتعافي من الكوارث محلياً
PYTHONDONTWRITEBYTECODE=1 python3 examples/reliability_dr_simulator.py

# 2. تشغيل بوابة إثبات البناء (12 اختباراً حتمياً في tmp_path)
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_reliability_dr_checkpoint.py
```

### توزيع الوقت المقترح (150 دقيقة)

1. **رياضيات ميزانية الأخطاء ومعدل الاستهلاك والنشر الكناري (25 دقيقة):** اشتقاق عتبتي `14.4x` و`6.0x` وتوصية أواخر 2026.
2. **قواعد `PrometheusRule` ومنع التنبيهات المتخلفة في [`notebook.ipynb`](notebook.ipynb) (35 دقيقة):** تدقيق `YAML` عبر `PyYAML + Pydantic` ومقارنة التنبيه المزدوج بالأحادي.
3. **التحويل متعدد المناطق وقاطع الدائرة عبر `VirtualClock` وتمرين `SQLite DR` (45 دقيقة):** اختبار `Active-Passive` و`Weighted` و`sqlite3.Connection.backup()` وكشف التلاعب ببصمة `SHA-256`.
4. **واجب إثبات البناء (45 دقيقة):** إكمال تحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومهام [`assignment.md`](assignment.md) واجتياز `12` اختباراً في `pytest`.

---

## المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200 / oEmbed 200)

### مراجع هندسية ومواصفات رسمية
- [Google SRE Workbook — Alerting on SLOs (Multi-Window, Multi-Burn-Rate)](https://sre.google/workbook/alerting-on-slos/) — المرجع القياسي لاشتقاق عتبات `14.4x` و`6.0x` والاقتران بين النوافذ الطويلة والقصيرة.
- [Google SRE Book — Embracing Risk & Error Budgets](https://sre.google/sre-book/embracing-risk/) — الأساس الهندسي لميزانيات الأخطاء وسياسات تجميد الإطلاقات.
- [Prometheus Operator Docs — `PrometheusRule` (`monitoring.coreos.com/v1`)](https://prometheus-operator.dev/docs/api-reference/api/#monitoring.coreos.com/v1.PrometheusRule) — المواصفة الرسمية لقوالب قواعد التسجيل والتنبيه في `Kubernetes`.
- [Python Official Docs — `sqlite3.Connection.backup()`](https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.backup) — التوثيق الرسمي للنسخ الاحتياطي الحي المتسق لقواعد `SQLite`.
- [AWS Well-Architected — Reliability Pillar](https://docs.aws.amazon.com/wellarchitected/latest/framework/reliability.html) — تصميم التحويل متعدد المناطق وضبط أهداف `RTO` و`RPO` وتمارين التعافي.

### شروحات مرئية منتقاة (YouTube)
- [freeCodeCamp.org — Certified Kubernetes Administrator (CKA) Prep](https://www.youtube.com/watch?v=Fr9GqFwl6NM) *(EN)* — تشغيل العناقيد عالية التوفر واستراتيجيات التعافي والترقية في `Kubernetes`.
- [freeCodeCamp.org — Kubernetes Course for Beginners](https://www.youtube.com/watch?v=d6WC5n9G_sM) *(EN)* — أساسيات النشر وفحوصات الجاهزية وإدارة الخدمات السحابية.

[المحطة السابقة: التقديم القابل للتوسع والتوسع التلقائي](../16-scalable-serving-and-autoscaling/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: تحسين التكلفة والأداء](../18-cost-and-performance-optimization/README.md)
