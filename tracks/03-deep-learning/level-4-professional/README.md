[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتقدم](../level-3-advanced/README.md)

---

# المستوى الرابع: المحترف — `Level 4: Professional`

> **المسار:** التعلّم العميق (`Deep Learning`) · **المحطات:** `16` – `20` · **المشروع الختامي:** [`project-optimize-document-scalable-dl-pipeline`](project-optimize-document-scalable-dl-pipeline/README.md)

يؤهل هذا المستوى لبناء وتشغيل أنظمة تعلّم عميق عالية الكفاءة والموثوقية على مستوى الإنتاج والبحث: اختيار المعمارية والقياس المعياري (`Sparse MoE` مع خسارة موازنة الحمل، وذاكرة تفعيلات المحوّل الدقيقة ونموذج `H100 Roofline`، وتحليل `torch.profiler` وانقطاعات `torch._dynamo.explain`)، وضغط النماذج والاستدلال الفعّال (عزل قنوات القيم الشاذة عبر `Per-Channel INT8` و`Blockwise NF4` و`FP8`، والتدريب الواعي بالتكميم `QAT/STE`، والتقليم المهيكل الفعلي مقابل القناع الصفري، والتصدير إلى `ONNX Runtime` وتحجيم `GQA/FP8 KV-Cache`)، والتدريب على نطاق واسع (تطابق تدرجات `Activation Checkpointing`، والتوازي ثلاثي الأبعاد `FSDP2/TP/PP` بوحدة `GiB` الثنائية ووصلات `NVLink` الحديثة، وقوانين `Chinchilla` مقابل التكلفة الكلية `Train+Serve TCO`)، وسلامة التعلّم العميق وبطاقات النماذج (مقيّم `FGSM / PGD` و`OOD AUROC` ومعايرة `ECE` وحظر أوزان `pickle` عبر `SafeTensors` ومدقّق `YAML / JSON` لامتثال `SDAIA / PDPL` و`EU AI Act` و`NIST AI RMF`)، والتجارب البحثية القابلة لإعادة الإنتاج (الحتمية الحرفية في `PyTorch`، ودراسات الاستبعاد عبر `5` بذور، وفواصل `Student-t` الدقيقة والاختبار المزدوج `ttest_rel` و`Cohen's d_z`)، انتهاءً بمشروع التخرّج القابل للتثبيت (`scalable_dl_pkg`).

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **16** | [اختيار المعمارية والقياس المعياري — **Architecture selection and benchmarking**](16-architecture-selection-and-benchmarking/README.md) | Colab Notebook | [`arch_pareto_benchmark.py`](16-architecture-selection-and-benchmarking/examples/arch_pareto_benchmark.py) |
| **17** | [الاستدلال الفعّال وضغط النماذج — **Efficient inference and compression**](17-efficient-inference-and-compression/README.md) | Colab Notebook | [`quantization_and_pruning.py`](17-efficient-inference-and-compression/examples/quantization_and_pruning.py) |
| **18** | [التدريب على نطاق واسع — **Training at scale**](18-training-at-scale/README.md) | Colab Notebook | [`scale_allreduce_chinchilla.py`](18-training-at-scale/examples/scale_allreduce_chinchilla.py) |
| **19** | [السلامة وبطاقات النماذج (Model Cards) — **Safety and model cards**](19-safety-and-model-cards/README.md) | Case Study Worksheet | [`worksheet.md`](19-safety-and-model-cards/worksheet.md) · [`model_card_auditor.py`](19-safety-and-model-cards/examples/model_card_auditor.py) |
| **20** | [مشروع بحثي قابل لإعادة الإنتاج — **Reproducible research project**](20-reproducible-research-project/README.md) | Colab Notebook | [`reproducible_ablation_harness.py`](20-reproducible-research-project/examples/reproducible_ablation_harness.py) |
| **مشروع** | [**مشروع المستوى: تحسين وتوثيق خط تعلّم عميق قابل للتوسع — Optimize and document scalable DL pipeline**](project-optimize-document-scalable-dl-pipeline/README.md) | Capstone Project | [`starter/scalable_dl_pkg/`](project-optimize-document-scalable-dl-pipeline/starter/scalable_dl_pkg/__init__.py) · [`starter/pyproject.toml`](project-optimize-document-scalable-dl-pipeline/starter/pyproject.toml) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 16](16-architecture-selection-and-benchmarking/README.md)
