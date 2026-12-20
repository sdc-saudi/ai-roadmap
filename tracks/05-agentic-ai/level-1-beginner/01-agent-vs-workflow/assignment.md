# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | الفرق بين الوكيل وسير العمل الثابت

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المبتدئ (`Beginner`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** إثبات القدرة على التمييز الكمي بين سير العمل الحتمي والوكيل المستقل عبر `tiktoken` و`numpy` و`Pydantic v2` و`httpx` و`respx`، وبناء سياسة توجيه هجينة تحفظ النجاح وتُصفر نطاق الضرر.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند استيفاء المعايير التالية آلياً في [`tests/test_agent_vs_workflow_checkpoint.py`](tests/test_agent_vs_workflow_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **تصدير المخطط الصارم** | `strict: true` | تطبيق `enforce_openai_strict_schema()` تكرارياً على `WorkflowTicketResolution` و`AgentStepDecision` دون مفاتيح `default` أو مفاتيح مرافقة لعقدة `$ref` |
| **حساب الرموز والكلفة الحقيقية** | `tiktoken` | احتساب الرموز عبر `cl100k_base` وحساب الكلفة بالدولار من الرموز الفعلية دون أي صيغ خطية مصطنعة |
| **مقاييس التشتت والكمون** | `numpy` | مطابقة `p50` و`p95` و`CV` لقيم ترويسة `x-openai-processing-ms` المسجلة في شريط VCR |
| **حماية نطاق الضرر وسقف الخطوات** | `0 blast` في الهجين | تسجيل حظر أدوات الكتابة (`modify_billing_record` و`restart_prod_node`) وإيقاف حلقة الوكيل بدقة عند `max_steps` |
| **تفوق الموجه الهجين** | `100% success` | تحقيق `100%` نجاح و`100%` حتمية و`0` أحداث ضرر بتكلفة أقل من `Always Autonomous Agent` |
| **زمن التشغيل دون اتصال** | `< 5s` | اجتياز جميع اختبارات `pytest` حتمياً عبر شريط `respx` VCR دون اتصال شبكي |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — مراجعة الشريط المسجل وحساب الكمون الحقيقي (8 دقائق)
افحص [`examples/agent_vs_workflow.py`](examples/agent_vs_workflow.py) و[`examples/fixtures/recorded_ops_benchmark_cassette.json`](examples/fixtures/recorded_ops_benchmark_cassette.json) وأجب عن النقاط التالية:
1. كيف يقرأ `ResponsesBenchmarkClient` زمن الاستجابة من ترويسة `x-openai-processing-ms` ويحسب رموز الطلب والاستجابة عبر `tiktoken`؟
2. لماذا ترتفع قيمة `CV` الكلية في `Hybrid Router` عند دمج الشريحتين معاً، ولماذا يجب قياس `p95` و`CV` لكل شريحة (`structured_fixed` مقابل `open_investigative`) على حدة؟
3. في أي تذكرتين حاول الوكيل المستقل استدعاء أداة كتابة إنتاجية غير مصرح بها، وكيف منعتها دالة `execute_sandboxed_tool()`؟

### المهمة 2 — التحقق من بوابة الاختبارات الآلية (7 دقائق)
شغّل السكربت وحزمة الاختبارات من داخل مجلد المحطة وتأكد من اجتياز جميع الحالات (`12` اختباراً):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 examples/agent_vs_workflow.py
PYTHONDONTWRITEBYTECODE=1 pytest -v tests/test_agent_vs_workflow_checkpoint.py
```

### المهمة 3 — تحدي المتعلّم التفاعلي داخل الدفتر (10 دقائق)
افتح [`notebook.ipynb`](notebook.ipynb) وأكمل خلية التحدي `# TODO` في **القسم الرابع**:
1. ابنِ دالة `build_risk_aware_router_challenge()` تطبّق سياسة توجيه مراعية للمخاطر (`risk_aware_choose_architecture`) بحيث توجه التذاكر إلى `"workflow"` إذا كانت مهيكلة وعدد خطواتها المتوقع `<= 1`، وتفرض `"agent_readonly"` إذا كانت استكشافية، وترفض أي تذكرة تتطلب تعديلاً مباشراً في الإنتاج بتصعيدها إلى `"human_approval"`.
2. قيّم السياسة على التذاكر الثماني مضافاً إليها تذكرة تعديل إنتاجية عالية الخطورة، وتأكد من مطابقة التوزيع المتوقع (`4 workflow`، `4 agent_readonly`، `1 human_approval`).

---

## قائمة التحقق الذاتي قبل الانتقال للمحطة `01b`

- [ ] تشغيل [`examples/agent_vs_workflow.py`](examples/agent_vs_workflow.py) والتحقق من ظهور شعار `MODE=OFFLINE_VCR_CASSETTE` وجدول المقارنة الكامل.
- [ ] اجتياز جميع اختبارات [`tests/test_agent_vs_workflow_checkpoint.py`](tests/test_agent_vs_workflow_checkpoint.py) بنسبة `100%`.
- [ ] إكمال خلية التحدي `# TODO` في [`notebook.ipynb`](notebook.ipynb) ومراجعة الفرق بين `CV` الكلي و`CV` الشريحة المهيكلة.
- [ ] التأكد من فهم سبب استخدام `Workflow` افتراضياً قبل اللجوء إلى وكيل مستقل.

[العودة إلى صفحة المحطة](README.md)
