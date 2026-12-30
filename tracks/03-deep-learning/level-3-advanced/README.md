[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المتوسط](../level-2-intermediate/README.md) · [المستوى التالي](../level-4-professional/README.md)

---

# المستوى الثالث: المتقدم — `Level 3: Advanced`

> **المسار:** التعلّم العميق (`Deep Learning`) · **المحطات:** `11` – `15` (تضم `14b`، إجمالي `6` محطات) · **المشروع الختامي:** [`project-fine-tune-benchmark-advanced-model`](project-fine-tune-benchmark-advanced-model/README.md)

يتعمق هذا المستوى في البنى والأساليب المتقدمة للتعلّم العميق الحديث باستخدام `PyTorch 2.x`: المعماريات التوليدية (`VAE` وتشخيص انهيار التوزيع اللاحق مقابل `KL-Warmup + Free-Bits` ومطابقة التدفق المستقيم `Rectified Flow` وجداول `DDPM`)، وتعلّم التمثيلات والتعلّم التبايني (`Symmetric InfoNCE` و`SigLIP` وتدقيق انهيار التمثيل عبر الرتبة الفعالة `SVD` والمسبار الخطي المجمّد مع تأطير `DINOv2` و`I-JEPA`)، والتدريب الموزع والدقة المختلطة (حدود `IEEE-754` الحقيقية بين `FP16` و`BF16` وتشغيل `torch.amp.autocast` وآلة `GradScaler` وتكافؤ تراكم التدرجات وتحليل ذاكرة `DDP` و`ZeRO-1/2/3 (FSDP2)`)، واستراتيجيات الضبط الدقيق الفعّال للمعاملات (`LoRA` و`DoRA` و`QLoRA NF4` وحفظ محوّلات `SafeTensors`)، ومحاذاة ما بعد التدريب وتقطير المعرفة (`SFT` المقنّع بالقيمة `-100` و`DPO` و`GRPO` وتقطير اللوجيتات والميزات الوسيطة)، ومنهجية تشخيص الأخطاء وقابلية التفسير العميقة (`Overfit-One-Batch` وخطافات `Forward/Backward` والتدرجات المتكاملة `IG` والمشفر الذاتي المتناثر `SAE`).

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **11** | [المعماريات التوليدية — **Generative architectures**](11-generative-architectures/README.md) | Colab Notebook | [`vae_and_diffusion_basics.py`](11-generative-architectures/examples/vae_and_diffusion_basics.py) |
| **12** | [تعلّم التمثيلات والتعلّم التبايني — **Representation and contrastive learning**](12-representation-and-contrastive-learning/README.md) | Colab Notebook | [`contrastive_infonce.py`](12-representation-and-contrastive-learning/examples/contrastive_infonce.py) |
| **13** | [التدريب الموزع والدقة المختلطة — **Distributed and mixed precision training**](13-distributed-and-mixed-precision-training/README.md) | Colab Notebook | [`mixed_precision_ddp_sim.py`](13-distributed-and-mixed-precision-training/examples/mixed_precision_ddp_sim.py) |
| **14** | [استراتيجيات الضبط الدقيق (Fine-Tuning) — **Fine-tuning strategies**](14-fine-tuning-strategies/README.md) | Colab Notebook | [`lora_adapter_finetune.py`](14-fine-tuning-strategies/examples/lora_adapter_finetune.py) |
| **14b** | [محاذاة ما بعد التدريب والتقطير — **Post-training alignment and distillation**](14b-post-training-alignment-and-distillation/README.md) | Colab Notebook | [`post_training_and_distillation.py`](14b-post-training-alignment-and-distillation/examples/post_training_and_distillation.py) |
| **15** | [تشخيص الأخطاء وقابلية التفسير العميقة — **Debugging and interpretability**](15-debugging-and-interpretability/README.md) | Colab Notebook | [`dl_diagnostics_and_saliency.py`](15-debugging-and-interpretability/examples/dl_diagnostics_and_saliency.py) |
| **مشروع** | [**مشروع المستوى: ضبط دقيق ومقارنة معيارية لنموذج متقدم — Fine-tune and benchmark advanced model**](project-fine-tune-benchmark-advanced-model/README.md) | Capstone Project | [`starter/l3_peft_pkg/run_l3_benchmark.py`](project-fine-tune-benchmark-advanced-model/starter/l3_peft_pkg/run_l3_benchmark.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 11](11-generative-architectures/README.md)
