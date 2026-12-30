[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى المبتدئ](../level-1-beginner/README.md) · [المستوى التالي](../level-3-advanced/README.md)

---

# المستوى الثاني: المتوسط — `Level 2: Intermediate`

> **المسار:** التعلّم العميق (`Deep Learning`) · **المحطات:** `06` – `10` · **المشروع الختامي:** [`project-transfer-learn-cnn-or-transformer`](project-transfer-learn-cnn-or-transformer/README.md)

ينتقل هذا المستوى من الشبكات العصبية الأساسية إلى المعماريات العميقة الواقعية باستخدام `PyTorch 2.x`: انتشار الإشارة عبر `12` طبقة وتطبيع `Pre-Norm RMSNorm` ومآزق `BatchNorm1d` واضمحلال الوزن المفصول في `AdamW`، وحساب الحقل الاستقبالي عبر `Autograd` والالتفاف العمقي القابل للفصل وكتل `ResNetPreAct` و`ConvNeXt`، وتجميع الدفعات المقنّعة باستخدام `ignore_index=-100` و`pack_padded_sequence` وتلاشي تدرج `BPTT` في `RNN/GRU/LSTM` مع جسر فضاء الحالة الانتقائي `Selective SSM`، وصولاً إلى آلية الانتباه والمحولات (`Transformers`) ونقل التعلّم (`Transfer Learning`).

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **06** | [التنظيم والتطبيع (Regularization & Normalization) — **Regularization and normalization**](06-regularization-and-normalization/README.md) | Colab Notebook | [`reg_and_norm_lab.py`](06-regularization-and-normalization/examples/reg_and_norm_lab.py) |
| **07** | [معماريات الشبكات الالتفافية (CNNs) — **CNN architectures**](07-cnn-architectures/README.md) | Colab Notebook | [`cnn_and_resnet_blocks.py`](07-cnn-architectures/examples/cnn_and_resnet_blocks.py) |
| **08** | [نماذج التسلسلات الزمنية والنصية — **Sequence models**](08-sequence-models/README.md) | Colab Notebook | [`rnn_gru_sequence.py`](08-sequence-models/examples/rnn_gru_sequence.py) |
| **09** | [آلية الانتباه والمحولات (Transformers) — **Attention and Transformers**](09-attention-and-transformers/README.md) | Colab Notebook | [`multihead_attention_transformer.py`](09-attention-and-transformers/examples/multihead_attention_transformer.py) |
| **10** | [نقل التعلّم (Transfer Learning) — **Transfer learning**](10-transfer-learning/README.md) | Colab Notebook | [`transfer_learning_stages.py`](10-transfer-learning/examples/transfer_learning_stages.py) |
| **مشروع** | [**مشروع المستوى: تطبيق نقل التعلّم على CNN أو Transformer — Transfer-learn CNN or transformer**](project-transfer-learn-cnn-or-transformer/README.md) | Capstone Project | [`starter/transfer_pipeline.py`](project-transfer-learn-cnn-or-transformer/starter/transfer_pipeline.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 06](06-regularization-and-normalization/README.md)
