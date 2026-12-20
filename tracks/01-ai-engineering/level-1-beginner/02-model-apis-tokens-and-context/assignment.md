# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | واجهات النماذج والرموز والسياق

> **المدة المقترحة:** 30 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** التحقق العملي من قياس خصوبة العربية مقابل الإنجليزية عبر `tiktoken` الحقيقي، وتطبيق اقتطاع النافذة المنزلقة مع حجز ميزانية الاستدلال، ومحاسبة تكلفة `Provider Prompt Caching` عبر `OpenAI Responses API` و`Anthropic Messages API`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء العتبات التالية آلياً في [`tests/test_tokens_checkpoint.py`](tests/test_tokens_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **خصوبة الرموز العربية (`tiktoken`)** | `cl100k > 3.5×` و`o200k < 2.2×` | إثبات انخفاض رموز العربية بأكثر من `45%` عند الانتقال من `cl100k_base` إلى `o200k_base` مع ثبات الإنجليزية |
| **حماية `system` وأحدث `user`** | `100% preserved` | بقاء رسالة `system` أول عنصر وأحدث سؤال `user` آخر عنصر دائماً مع احترام `available_input_budget` ورفع `ContextBudgetExceededError` عند عدم الكفاية |
| **حماية هامش المخرج الظاهر** | `max_out > reasoning` | رفض أي تهيئة `ReasoningBudgetConfig` تساوي أو تتجاوز فيها رموز الاستدلال سقف `max_output_tokens` |
| **عقود `OpenAI` و`Anthropic`** | `HTTP 200` عبر `respx` | تطابق حمولات `instructions`/`reasoning`/`prompt_cache_key` في OpenAI و`cache_control`/`thinking` في Anthropic |
| **دقة محاسبة الكاش** | `Inclusive` مقابل `Additive` | طرح `cached_tokens` من إجمالي OpenAI وجمع حقول `cache_creation` + `cache_read` + `input_tokens` في Anthropic مع وفورات موجبة في الجولات الدافئة |
| **حماية الوضع الحي** | `0` تشغيل صامت بلا مفتاح | رفض `DualModeAPIContractClient(transport_mode="LIVE_API")` العمل عند غياب المفتاح وتحديث شعار الوضع بصدق |

---

## المهام التطبيقية المطلوبة (30 دقيقة)

### المهمة 1 — فحص خصوبة الرموز العربية والبديل المعزول (10 دقائق)
افحص [`examples/token_budget_manager.py`](examples/token_budget_manager.py) وتأكد من:
1. كيفية استدعاء `tiktoken.get_encoding("o200k_base")` و`cl100k_base` أولاً قبل أي بديل `byte-BPE` معزول.
2. سبب إضافة `TOKENS_PER_MESSAGE_OVERHEAD = 4` و`REPLY_PRIMING_TOKENS = 3` داخل `count_messages_tokens()` بدلاً من عدّ النصوص منفصلة.

### المهمة 2 — مقارنة الكاش البارد والدافئ بين OpenAI وAnthropic (10 دقائق)
افحص [`examples/fixtures/recorded_api_contracts.json`](examples/fixtures/recorded_api_contracts.json) والدالتين `parse_openai_responses_usage()` و`parse_anthropic_messages_usage()` ثم تحقق من:
1. لماذا تكون تكلفة الجولة الأولى (`cold_prefix`) في Anthropic أعلى من الخط الأساسي بنسبة `25%` على البادئة (`1.25×`)، ثم تنقلب إلى وفر يتجاوز `50%` بدءاً من الجولة الثانية (`warm_prefix` بمعامل `0.10×`).
2. لماذا يتساوى `total_input_tokens == 2400` في كلا المزوّدين رغم اختلاف قيمة `usage.input_tokens` الخام (`2400` في OpenAI مقابل `352` في Anthropic).

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل دالة التحدي `# TODO` في **القسم الرابع** (`estimate_bilingual_monthly_budget()`):
1. احسب التكلفة الشهرية (`30` يوماً × `1,000` طلب يومياً) لنص عربي مخصّص تقيس رموزه فعلياً عبر `tokens_mod.count_tokens(..., "o200k_base")`.
2. قارن التكلفة الشهرية دون كاش مقابل تفعيل `Prompt Caching` بنسبة إصابة `80%` على بادئة طولها `2,048` رمزاً في كل من `gpt-4.1-mini` و`claude-sonnet-4-20250514`.

---

## أوامر التحقق النهائي

شغّل الأوامر التالية من داخل مجلد المحطة وتأكد من اجتياز جميع الاختبارات بصفر أخطاء:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/token_budget_manager.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_tokens_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `03`

- [ ] تشغيل [`examples/token_budget_manager.py`](examples/token_budget_manager.py) ومراجعة جدول خصوبة `cl100k_base` مقابل `o200k_base`.
- [ ] اجتياز جميع اختبارات [`tests/test_tokens_checkpoint.py`](tests/test_tokens_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية `# TODO` في [`notebook.ipynb`](notebook.ipynb) لحساب الميزانية الشهرية مع الكاش وبدونه.
- [ ] التمييز بدقة بين دلالة `usage.input_tokens` الشاملة في OpenAI والتراكمية في Anthropic.

[العودة إلى صفحة المحطة](README.md)
