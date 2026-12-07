[⬅️ المحطة السابقة](../01-ai-systems-and-lifecycle/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-prompt-design-and-structured-output/README.md)

---

# المحطة 02 — `Model APIs, tokens & context` | واجهات النماذج والرموز والسياق

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/01-ai-engineering/level-1-beginner/02-model-apis-tokens-and-context/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | هندسة الذكاء الاصطناعي (`AI Engineering`) |
| **المستوى** | المستوى المبتدئ (`Beginner`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 01 — أنظمة الذكاء الاصطناعي](../01-ai-systems-and-lifecycle/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/token_budget_manager.py`](examples/token_budget_manager.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عند استدعاء أي نموذج لغوي عبر الواجهة البرمجية (`API`)، يتم القياس والتسعير وحدود الذاكرة بوحدة **الرموز (`Tokens`)** وليس بعدد الأحرف أو الكلمات.  
في النصوص العربية تحديداً، تستهلك الكلمة الواحدة عدداً أكبر من الرموز مقارنة بالإنجليزية؛ وإهمال حساب ميزانية الرموز (`Token Budget`) ونافذة السياق (`Context Window`) يؤدي إما إلى تضخم التكلفة فجأة أو فشل الطلب عند تجاوز الحد الأقصى، أو حذف تعليمات النظام (`System Prompt`) عن طريق الخطأ أثناء اقتطاع المحادثات الطويلة!

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. فهم دورة الرسائل (`system`، و`user`، و`assistant`) ومعاملات التحكم الأساسية (`temperature`، و`max_tokens`، و`top_p`).
2. تقدير عدد الرموز (`Tokens`) وتكلفة الطلب التقديرية للنصوص الإنجليزية والعربية قبل إرساله.
3. تطبيق استراتيجية **النافذة المنزلقة (`Sliding Window`)** لإدارة المحادثات الطويلة مع تثبيت رسالة `system` وحجز ميزانية للمخرجات (`Output Reserve`).
4. تجنّب أخطاء اقتطاع السياق وتجاوز الحدود في بيئة الإنتاج.

---

## 3. الشرح المفاهيمي والتقني المركز

### تشريح ميزانية نافذة السياق (Context Window Budgeting)

```mermaid
flowchart LR
    WIN["إجمالي نافذة النموذج (Context Window)"] --> SYS["1. System Prompt (محجوز دائماً)"]
    WIN --> HIST["2. History + Retrieved Docs (تُدار بالنافذة المنزلقة)"]
    WIN --> CUR["3. Current User Query"]
    WIN --> OUT["4. Reserved Max Output Tokens"]
```

### المعاملات الحاكمة لاستدعاء النموذج

| المعامل | الدور الهندسي | القيمة الموصى بها حسب المهمة |
| :--- | :--- | :--- |
| `temperature` | التحكم بعشوائية اختيار الرمز التالي | `0.0 – 0.2` للاستخراج ومخرجات JSON و`RAG`؛ `0.7` للكتابة الإبداعية |
| `max_tokens` | الحد الأقصى لرموز **المخرجات** فقط | يُحدَّد بوضوح دائماً لمنع التوليد المفرط وحجز الميزانية |
| `system` message | دستور السلوك، التنسيق، والقيود الأمنية | تبقى ثابتة دائماً ولا تُحذف أثناء تقليص سجل المحادثة |

### أبرز الأخطاء الشائعة في الواقع

| الخطأ الشائع | أثره الفعلي | الحل الهندسي الصحيح |
| :--- | :--- | :--- |
| افتراض أن السياق العربي يساوي الإنجليزي في الرموز | قد يستهلك النص العربي `1.8×–2.5×` رموزاً أكثر | استخدام معادلة تقدير تراعي الحروف غير اللاتينية أو `tiktoken` |
| حذف أقدم رسائل المحادثة دون استثناء `messages[0]` | ضياع تعليمات `System Prompt` في منتصف المحادثة! | عزل رسالة `system` أولاً ثم قص رسائل `user/assistant` الأقدم فقط |
| نسيان طرح `max_output_tokens` من الحد الأقصى | رفض الطلب من الواجهة البرمجية (`API`) عند امتلاء نافذة السياق | احتساب `available_input = context_limit - max_output_tokens` |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Building Systems with the ChatGPT API](https://www.deeplearning.ai/short-courses/building-systems-with-the-chatgpt-api/) — وحدات Language Models, Tokens, and Classification.
- [Microsoft Generative AI for Beginners](https://learn.microsoft.com/en-us/shows/generative-ai-for-beginners/) — شرح الرموز (`Tokens`) وتصميم الرسائل وتأثيرها على السلوك والتكلفة.

### ب) مصادر إضافية مختارة
- [OpenAI Tokenizer & Token Counting Guide](https://platform.openai.com/tokenizer) — أداة بصرية تفاعلية لمقارنة تقطيع النصوص العربية والإنجليزية.
- [Anthropic — Context Windows & Token Counting](https://docs.anthropic.com/en/docs/build-with-claude/context-windows) — شرح معماري واضح لإدارة السياق والمحادثات الممتدة.


### ج) شروحات فيديو مختارة (YouTube)
- [Andrej Karpathy — Let's Build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) *(EN)* — *شرح عميق لعملية التقطيع وحساب الرموز داخل النماذج.*
- [freeCodeCamp.org — APIs for Beginners (Full Course)](https://www.youtube.com/watch?v=WXsD0ZgxjRw) *(EN)* — *أساسيات الاتصال بواجهات البرمجة وإدارة الحمولات والحدود.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

ينفّذ المثال مديراً عملياً لميزانية الرموز (`TokenBudgetManager`) يقدّر رموز النصوص العربية والإنجليزية، ويحسب التكلفة التقديرية، ويقتطع سجل المحادثة الطويل بنمط النافذة المنزلقة مع **ضمان بقاء `system` وأحدث سؤال للمستخدم**.

1. التشغيل التفاعلي على Colab عبر زر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي:
   ```bash
   python3 examples/token_budget_manager.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — حساب التكلفة الشهرية وتقليص المحادثة ضمن حد السياق (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فهم العلاقة بين نافذة السياق (`Context Window`)، رموز الإدخال، و`max_tokens` للمخرجات.
- [ ] إدراك تفاوت استهلاك الرموز بين العربية والإنجليزية وحسابه قبل إرسال الطلب.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/token_budget_manager.py`](examples/token_budget_manager.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../01-ai-systems-and-lifecycle/README.md) · [📚 المستوى المبتدئ](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../03-prompt-design-and-structured-output/README.md)
