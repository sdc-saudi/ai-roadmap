[المشروع السابق: نموذج لغوي مضبوط بدقة مع تقييم شامل](../../level-3-advanced/project-fine-tuned-llm-with-evaluation/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: كفاءة الاستدلال والتكميم](../17-inference-efficiency-and-quantization/README.md)

---

# المحطة 16b — `Reasoning Models, GRPO & Test-Time Compute` | نماذج الاستدلال وخوارزمية `GRPO` وتوسيع حوسبة وقت الاختبار

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/04-nlp-generative-ai/level-4-professional/16b-reasoning-models-grpo-and-test-time-compute/notebook.ipynb)

| الخاصية | القيمة |
| :--- | :--- |
| **المسار والمستوى** | اللغة والذكاء التوليدي (`NLP & Generative AI`) — المستوى المحترف (`Level 4: Professional`) |
| **الصيغة والبيئة** | دفتر تفاعلي (`Colab Notebook` على `T4 GPU` أو `CPU` بحتمية كاملة دون اتصال باستخدام `torch` و`transformers` و`peft` و`numpy` و`matplotlib` و`pydantic` مع رسوم `PNG` مدمجة) |
| **الوقت الواقعي** | **180 دقيقة** (`40 د` التحوّل من التفضيل البشري إلى التعلّم المعزّز بمكافآت قابلة للتحقّق `RLVR` واشتقاق `GRPO` ومقدّر `Schulman k3 KL` + `50 د` تنفيذ حلقة `GRPO` حقيقية في `PyTorch` على `Qwen2ForCausalLM + PEFT LoRA` مع متحققات برمجية ثنائية اللغة + `45 د` قياس توسيع حوسبة وقت الاختبار عبر `Pass@k` و`Self-Consistency` و`Best-of-N` و`Step-Level PRM` + `45 د` الدفتر والواجب وبوابة `pytest`) |
| **المتطلبات السابقة** | [مشروع المستوى المتقدم — نموذج لغوي مضبوط بدقة مع تقييم شامل](../../level-3-advanced/project-fine-tuned-llm-with-evaluation/README.md) · **ملاحظة معمارية:** دُمجت موضوعات بوابات النماذج والتوجيه والتخزين المؤقت وقابلية التوسّع في [المسار `01` — المحطة `12`](../../../01-ai-engineering/level-3-advanced/12-model-routing-and-caching/README.md) و[المسار `01` — المحطة `15`](../../../01-ai-engineering/level-4-professional/15-architecture-and-scalability/README.md) لتتخصّص هذه المحطة في هندسة نماذج الاستدلال |
| **ملفات العمل** | [`notebook.ipynb`](notebook.ipynb) · [`examples/grpo_and_test_time_compute.py`](examples/grpo_and_test_time_compute.py) · [`assignment.md`](assignment.md) |
| **اختبار إثبات البناء** | [`tests/test_grpo_checkpoint.py`](tests/test_grpo_checkpoint.py) |

---

## 1. المشكلة الهندسية والقرار المعماري

في `2025` و`2026` تغيّر محور تعظيم قدرات النماذج اللغوية من الاعتماد الحصري على توسيع بيانات ما قبل التدريب إلى محورين متكاملين: **التعلّم المعزّز بمكافآت قابلة للتحقّق البرمجي (`RLVR — Reinforcement Learning with Verifiable Rewards`)** أثناء التدريب اللاحق، و**توسيع حوسبة وقت الاختبار (`Test-Time Compute Scaling`)** أثناء الاستدلال. في المهام ذات الحقيقة الموضوعية القابلة للفحص (الرياضيات، وتوليد الشيفرة، والتحقّق من مخططات `JSON` الصارمة، وتقييم التعبيرات المنطقية عبر `AST`)، يستطيع متحقّق برمجي حتمي منح مكافأة دقيقة بلا نموذج مكافأة عصبي قابل للتحايل (`Reward Hacking`).

ولكي يصبح هذا التدريب ممكناً دون مضاعفة استهلاك ذاكرة البطاقة الرسومية، استغنت خوارزمية **`GRPO` (`Group Relative Policy Optimization`)** عن شبكة الناقد (`Critic / Value Network`) التي تتطلبها `PPO`: بدلاً من تدريب نموذج ضخم إضافي لتقدير خط الأساس، تولّد السياسة الحالية $\pi_\theta$ **مجموعة من $G$ محاولات (`Rollouts`)** لكل سؤال، وتقيّمها بالمتحقّق الحتمي، ثم تحسب **الأفضلية النسبية داخل المجموعة (`Group-Relative Advantage`)** مع كبح انحراف السياسة عن النموذج المرجعي $\pi_{\text{ref}}$ بمقدّر **`Schulman k3 KL`** غير المتحيّز والموجب دائماً.

### التوصية الإنتاجية الافتراضية (2026) والمفاضلات

| البُعد الهندسي | التوصية الافتراضية (2026) | متى تختار البديل؟ | ما يجب تجنبه في الإنتاج |
| :--- | :--- | :--- | :--- |
| **تدريب الاستدلال (`RLVR`)** | **ضبط بارد قصير (`Cold-Start SFT`) متبوعاً بخوارزمية `GRPO` (`trl.GRPOTrainer` + `PEFT LoRA`) ومكافآت برمجية حتمية (`Format + Exact Verifier`)** | استخدم `DPO` أو `SimPO` ([المحطة `11b`](../../level-3-advanced/11b-post-training-sft-dpo-and-alignment/README.md)) للمهام الإبداعية التي تفتقر إلى متحقّق برمجي حتمي | تشغيل `GRPO` من الصفر دون ضبط بارد يضمن توليد بنية `<think>...</think><ans>...</ans>` مما يصفّر تباين المجموعة |
| **توسيع حوسبة وقت الاختبار (`Test-Time Compute`)** | **التصويت بالأغلبية (`Self-Consistency`) للمهام الرياضية المحددة، و`Best-of-N` مع متحقّق خطوات (`Step-Level PRM`) أو متحقّق برمجي (`Unit Tests / JSON Schema`) للمسائل المركّبة** | اكتفِ بقياس `Pass@1` (`N = 1`) عند انخفاض صعوبة السؤال أو ضيق ميزانية الكمون | تطبيق `Best-of-16` على كل استعلام بسيط مما يضاعف الفاتورة `16×` دون عائد دقة ملموس |
| **ضبط كبح الانحراف (`KL Penalty`)** | **مقدّر `Schulman k3 KL` مع $\beta \in [0.01, 0.05]$ ومراقبة طول التفكير ومعدل النجاح معاً** | خفّض $\beta$ تدريجياً (`Dr. GRPO / DAPO`) في الجولات المتأخرة إذا استقرّ النموذج وتوقّف استكشافه | إلغاء حد `KL` كلياً (`beta = 0`) مما يقود إلى انهيار التنوع اللغوي واختلاق رموز غير مقروءة |

> **متى لا تستخدم نماذج الاستدلال الطويل أو توسيع `Best-of-N`؟**
> لا توجّه الاستعلامات البسيطة (مثل التصنيف المباشر، واستخراج الكيانات القصيرة، وإجابات الأسئلة الشائعة المخزّنة مؤقتاً) إلى ميزانية تفكير عالية أو `N >= 8`؛ لأن زمن أول رمز (`TTFT`) وتكلفة رموز التفكير الخفية سيرتفعان بلا مبرّر. استخدم موجّهاً خفيفاً (كما في [المسار `01` — المحطة `12`](../../../01-ai-engineering/level-3-advanced/12-model-routing-and-caching/README.md)) يخصّص حوسبة وقت الاختبار للأسئلة المعقّدة فقط.

---

## 2. الآلية الرياضية والحدس الهندسي (`KaTeX`)

```mermaid
flowchart LR
    PRM["Bilingual Prompt x<br/>(Arithmetic · JSON · AST)"] --> GEN["Policy pi_theta (Qwen2 + LoRA)<br/>Sample Group G Rollouts"]
    GEN --> VER["Deterministic RLVR Verifiers<br/>Format + Exact Math / JSON / Safe AST"]
    VER --> ADV["Group-Relative Advantage<br/>A_i = (r_i - mu_G) / (sigma_G + eps)"]
    GEN --> REF["Frozen Ref Model pi_ref<br/>Schulman k3 KL Penalty"]
    ADV --> UPD["Clipped GRPO Surrogate Loss<br/>AdamW Update (No Critic Network)"]
    REF --> UPD
    UPD --> TTC["Test-Time Compute Scaling<br/>Pass@N · MajVote · Best-of-N · Step PRM"]
```

### 1. الأفضلية النسبية داخل المجموعة (`Group-Relative Advantage`)

لكل سؤال $x$ ومجموعة محاولات $\{y_1, \dots, y_G\}$ بمكافآت برمجية حتمية $\{r_1, \dots, r_G\}$:

$$\hat{A}_i = \frac{r_i - \mu_G}{\sigma_G + \varepsilon}, \qquad \mu_G = \frac{1}{G}\sum_{j=1}^{G} r_j, \qquad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_G)^2}$$

### 2. دالة هدف `GRPO` المقصوصة ومقدّر `Schulman k3 KL`

بفرض النسبة الاحتمالية للرمز $r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$، يكون هدف `GRPO`:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\left[\min\!\Bigl(r_{i,t}(\theta)\hat{A}_i,\;\operatorname{clip}\bigl(r_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\bigr)\hat{A}_i\Bigr) - \beta\, D_{\text{KL}}^{\text{k3}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)\right]$$

حيث يُحسب مقدّر **`Schulman k3 KL`** (المضمون عدم سالبيته عند كل رمز لأن $e^u - u - 1 \ge 0$):

$$D_{\text{KL}}^{\text{k3}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right) = \frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - \log\frac{\pi_{\text{ref}}(y_{i,t} \mid x, y_{i,<t})}{\pi_\theta(y_{i,t} \mid x, y_{i,<t})} - 1$$

### 3. مقدّر `Pass@k` غير المتحيّز (`Unbiased Pass@k`) لحوسبة وقت الاختبار

عند توليد $n$ محاولة مستقلة تنجح منها $c$ محاولات وفق المتحقّق البرمجي:

$$\text{Pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}$$

---

## 3. أعطال تدريب `GRPO` وحوسبة وقت الاختبار ودليل التشخيص السريع

| العطل الإنتاجي الشائع | البصمة الظاهرة | السبب الجذري | الإصلاح الهندسي |
| :--- | :--- | :--- | :--- |
| **1. تلاشي التدرّج بسبب صفرية تباين المجموعة** | $\sigma_G = 0$ و$\hat{A}_i = 0$ لمعظم الأسئلة | جميع المحاولات تفشل معاً (السؤال صعب جداً) أو تنجح معاً (سهل جداً) | تطبيق ضبط بارد قصير أولاً، وترشيح دفعات الأسئلة ذات الصعوبة المتوسطة، وزيادة $G$ أو الحرارة $T$ |
| **2. التحايل على المتحقّق البرمجي (`Verifier Hacking`)** | ارتفاع مكافأة `GRPO` دون تحسّن الدقة الحقيقية | مكافأة تنسيق رخوة أو استخدام `eval()` غير مقيّد أو مطابقة نصية جزئية | استخدام متحقّق `AST` مقيّد بالعمليات الحسابية الصرفة ومحلّل `json.loads` صارم وفصل مكافأة التنسيق عن الإجابة |
| **3. تضخّم طول التفكير وانهيار `KL`** | قفز $D_{\text{KL}}^{\text{k3}} > 2.0$ وتكرار عبارات حشو داخل `<think>` | قيمة $\beta$ صغيرة جداً أو غياب سقف طول للمحاولة | تثبيت $\beta \in [0.02, 0.05]$ مع قص التدرّجات (`clip_grad_norm_`) وتقييد `max_new_tokens` |
| **4. تفوّق `Pass@16` النظري مع فشل الاختيار الفعلي** | فجوة كبيرة بين `Pass@16` و`Majority Vote` | الإجابات الخاطئة تتكرر بأغلبية أعلى من الإجابة الصحيحة | استبدال التصويت الأعمى بمتحقّق خطوات (`Step-Level PRM`) أو متحقّق تنفيذ برمجي يعاقب الخطوات المغلوطة |

---

## 4. التطبيق العملي (`notebook.ipynb` + `examples/`)

1. افتح [`notebook.ipynb`](notebook.ipynb) محلياً أو عبر **Open in Colab** لاستعراض **اللوحة التشخيصية المدمجة (`image/png`)**: مسار صعود مكافأة `RLVR` ومعدل النجاح مع تباعد `Schulman k3 KL`، ومنحنيات توسيع حوسبة وقت الاختبار (`Pass@N` و`Majority Voting` و`Best-of-N ORM` و`Step-Level PRM`) عبر $N \in \{1, 2, 4, 8, 16\}$، وتوزيع الأفضليات النسبية $\hat{A}_i$، ثم أكمل تحدي المتعلّم (`# TODO`).
2. شغّل السكربت المستقل وبوابة `pytest` محلياً دون أي اتصال بالشبكة:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/grpo_and_test_time_compute.py --out /tmp/sdc_t04_s16b.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_grpo_checkpoint.py
```

---

## 5. المصادر التعليمية المفتوحة (متحقق منها حياً — HTTP 200)

### مراجع هندسية وأوراق تأسيسية
- [DeepSeek-AI (2025) — DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) — الورقة المرجعية لنماذج الاستدلال المفتوحة وتدريب `RLVR` و`GRPO` والضبط البارد.
- [Shao et al. (2024) — DeepSeekMath: Pushing the Limits of Mathematical Reasoning (GRPO Origin)](https://arxiv.org/abs/2402.03300) — الاشتقاق الرياضي الكامل لخوارزمية `GRPO` والاستغناء عن شبكة الناقد ومقدّر `k3 KL`.
- [Snell et al. (2024) — Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) — الدراسة المرجعية لمفاضلة حوسبة وقت الاختبار (`Best-of-N` و`PRM` والبحث الشجري) مقابل تكبير النموذج.
- [Lightman et al. (ICLR 2024) — Let's Verify Step by Step (PRM800K)](https://arxiv.org/abs/2305.20050) — مقارنة المتحقّق المرحلي (`PRM`) بالمتحقّق النهائي (`ORM`) في الاستدلال الرياضي.
- [Wang et al. (ICLR 2023) — Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) — التأسيس العلمي للتصويت بالأغلبية عبر مسارات استدلال متعددة.
- [Hugging Face TRL — GRPOTrainer Documentation](https://huggingface.co/docs/trl/main/en/grpo_trainer) — التوثيق العملي الرسمي لتشغيل `GRPO` مع `PEFT` و`vLLM` في الإنتاج.

### شروحات فيديو مختارة (YouTube)
- [StatQuest with Josh Starmer — Reinforcement Learning with GRPO, Clearly Explained!!!](https://www.youtube.com/watch?v=4XqexiQSx_Y) *(EN — شرح بصري ورياضي واضح لحساب الأفضلية النسبية ومقارنة `GRPO` مع `PPO`)*.
- [codified — DeepSeek-R1 Explained: Pure RL, GRPO & Emergent Reasoning (2025 Paper)](https://www.youtube.com/watch?v=WlObXJlQxx8) *(EN — تفصيل معمارية `DeepSeek-R1` ومسار `Cold-Start SFT` إلى `RLVR`)*.
- [Andrej Karpathy — Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) *(EN — الجزء الأخير يتناول التعلّم المعزّز بمكافآت قابلة للتحقّق ونماذج الاستدلال الحديثة)*.
- [Stanford Online — CS336: Language Modeling from Scratch (Spring 2026، 18 محاضرة)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) *(EN — محاضرات التدريب اللاحق والتعلّم المعزّز وكفاءة الأنظمة اللغوية)*.

---

[المشروع السابق: نموذج لغوي مضبوط بدقة مع تقييم شامل](../../level-3-advanced/project-fine-tuned-llm-with-evaluation/README.md) · [المستوى المحترف](../README.md) · [فهرس المسار](../../README.md) · [المحطة التالية: كفاءة الاستدلال والتكميم](../17-inference-efficiency-and-quantization/README.md)
