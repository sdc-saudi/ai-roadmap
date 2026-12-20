# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | توجيه النماذج والتخزين المؤقت الدلالي

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المتقدم (`Advanced`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من بناء بوابة توجيه وتخزين مؤقت من طبقتين (`Exact SHA-256` + `Qdrant Semantic Cache >= 0.92`) مع عزل صارم للمستأجرين والصلاحيات، وحارس منع تسميم الكاش (`PII` والامتناع والثقة المنخفضة والبيانات اللحظية)، وموجّه تعاقب يرفع الكفاءة المالية فوق `65%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء جميع المؤشرات التالية آلياً في [`tests/test_routing_and_caching_checkpoint.py`](tests/test_routing_and_caching_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **حد عتبة التشابه الدلالي (`Floor`)** | `>= 0.92` إلزامياً | رفض أي تهيئة بعتبة `0.72` أو `0.82` أو `0.85` أو `0.919` عبر `Pydantic v2` و`TwoTierScopedCache` |
| **منع تصادم النوايا المتعاكسة** | `0 false collisions` | رفض تطابق `"كيف أحذف حسابي؟"` مع `"كيف أنشئ حساباً؟"` (`cos ~ 0.865 < 0.92`) بينما تتطابق الصياغات المترادفة (`>= 0.92`) |
| **عزل `Qdrant` للمستأجر والصلاحية** | `100% isolated` | منع تسرب كاش `tenant-a:member` إلى `tenant-a:admin` أو إلى `tenant-b:member` عبر `Filter` و`FieldCondition` |
| **انتهاء صلاحية الكاش (`TTL`)** | إبطال فوري بعد `ttl_sec` | انتهاء صلاحية طبقتي `Exact` و`Qdrant Semantic` عند تجاوز الساعة الزمنية لمدة `ttl_sec` |
| **حارس تسميم الكاش (`Poisoning Guard`)** | `100% blocked` | منع تخزين الردود الممتنعة (`abstained=True`)، ومنخفضة الثقة (`< 0.80`)، والحاوية على `PII`، والاستعلامات اللحظية (`الآن` / `today`) |
| **التصعيد التعاقبي (`Cascade Router`)** | تصعيد تلقائي عند الفشل | محاولة `gpt-4.1-mini` أولاً للمهام المتوسطة والتصعيد إلى `gpt-4.1` (`medium`) عند انخفاض الثقة أو فشل المخطط الصارم |
| **نسبة التوفير المالي وزمن التنفيذ** | `savings >= 65%` و`< 5s` | اجتياز جميع اختبارات `pytest` حتمياً بصفر تحذيرات وبلا اتصال شبكي خارجي |

---

## المهام التطبيقية المطلوبة (35 دقيقة)

### المهمة 1 — مراجعة عتبة `>= 0.92` وعزل `Qdrant` المزدوج (10 دقائق)
افحص `GatewayConfig` و`TwoTierScopedCache` في [`examples/router_and_semantic_cache.py`](examples/router_and_semantic_cache.py)، وتأكد من الآتي:
1. أي محاولة لضبط `similarity_threshold` أقل من `0.92` ترفع `ValidationError` أو `ValueError` فوراً.
2. استعلام `QdrantClient.query_points()` يمرّر `Filter(must=[FieldCondition(key="tenant_id", ...), FieldCondition(key="role", ...)])` دون استثناء.
3. الزوج العدائي `"كيف أحذف حسابي؟"` مقابل `"كيف أنشئ حساباً؟"` يحصل على `cosine ~ 0.865` فيُرفض تلقائياً عند `0.92`.

### المهمة 2 — التحقق من حارس التسميم ومسار التعاقب (`Cascade`) (15 دقيقة)
1. افحص `CachePoisoningGuard.evaluate()` وتأكد من تغطيتها للأنماط الأربعة: البريد الإلكتروني، الجوال السعودي/الدولي (`+9665...` / `05...`)، رقم الهوية الوطنية/الإقامة (`1xxxxxxxxx` / `2xxxxxxxxx`)، وأرقام البطاقات، بالإضافة للامتناع والبيانات اللحظية.
2. تتبّع مسار التعاقب في `RoutedCachedGateway.ask()` عند تمرير `cascade_low_confidence_fast` و`cascade_malformed_schema_fast` وتأكد من انتقال التنفيذ إلى `gpt-4.1` بجهد `medium` وتسجيل `escalation_reason`.

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الخامس**:
1. أنشئ بوابة بساعة قابلة للتحكم (`clock`) ومدة `ttl_sec=15.0`، اختبر إصابة الكاش عند `t=5s` ثم انتهاء الصلاحية عند `t=20s`.
2. اختبر عبر `CachePoisoningGuard` إجابة تحوي رقم جوال سعودي (`0559876543`) وتأكد أن `cacheable == False` مع وجود `pii_phone`.
3. شغّل استعلاماً متوسطاً عبر التعاقب وتأكد من ارتفاع `metrics().cascade_escalations` إلى `1`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء وصفر تحذيرات:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/router_and_semantic_cache.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_routing_and_caching_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `13`

- [ ] تشغيل [`examples/router_and_semantic_cache.py`](examples/router_and_semantic_cache.py) والتحقق من ظهور شعار الوضع الصريح (`MODE=OFFLINE_VCR_CASSETTE` أو `MODE=LIVE_API`).
- [ ] اجتياز جميع اختبارات [`tests/test_routing_and_caching_checkpoint.py`](tests/test_routing_and_caching_checkpoint.py) بنسبة `100%` وبصفر تحذيرات.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) والتحقق من رفض التصادمات تحت `0.92`.
- [ ] التحقق من منع تخزين أي رد يحوي بيانات `PII` أو امتناعاً أو بيانات لحظية داخل طبقتي الكاش.

[العودة إلى صفحة المحطة](README.md)
