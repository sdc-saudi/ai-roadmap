# بوابة إثبات البناء — `Proof-of-Build Checkpoint` | نماذج التسلسلات الزمنية والنصية

> **المدة المقترحة:** 25 دقيقة · **المستوى:** المتوسط (`Level 2: Intermediate`) · **الاعتماد:** `quality_tier: 1`
> **الهدف:** بناء `DataLoader` مع `collate_fn` ديناميكي وإثبات فساد إهمال `ignore_index=-100`، والتحقق من ثبات `pack_padded_sequence` (`< 1e-6`)، وقياس تلاشي تدرج `BPTT` وتحدي الإشارة المؤجلة (`T=32`) عبر `nn.RNN` و`nn.GRU` و`nn.LSTM` و`SelectiveSSMBlock`، ثم اجتياز حزمة `pytest` بنسبة `100%`.

---

## معايير القبول الموضوعية (`Acceptance Gate`)

يُعدّ هذا الواجب مكتملاً فقط عند تحقق جميع العتبات التالية آلياً في [`tests/test_sequence_models_checkpoint.py`](tests/test_sequence_models_checkpoint.py):

| المؤشر | العتبة الإلزامية | ما الذي يتحقق منه الاختبار؟ |
| :--- | :---: | :--- |
| **نزاهة `collate_fn` و`ignore_index=-100`** | ثبات `< 1e-6` مع `+8` أعمدة حشو مقابل فساد غير مقنّع `> 0.1` | منع تلوّث الخسارة وتدرجات الأوزان بمواقع `<PAD>` |
| **ثبات `pack_padded_sequence`** | خطأ `h_n` والمخرجات الصالحة `< 1e-6` مقابل فساد غير محزوم `> 0.1` | منع استمرار `nn.GRU` في تحديث حالته على رموز الحشو |
| **تدفق تدرج `BPTT` وتحدي `T=32`** | `RNN` يتلاشى (`t0/t_last < 1e-8` ودقة `< 65%`) بينما `GRU`/`LSTM`/`SSM >= 90%` | الإثبات الفعلي عبر `Autograd` لتفوق البوابات وفضاء الحالة على `Vanilla RNN` |
| **سببية `SelectiveSSMBlock`** | تغيّر البادئة `< 1e-6` عند اضطراب المستقبل (`strictly_causal=True`) | عدم تسرّب معلومات الخطوات المستقبلية إلى المخرجات الحالية |
| **الرسوم التشخيصية `--out`** | ملف `PNG` صالح (`\x89PNG`) | تصدير اللوحة ثلاثية المحاور (تدرج `BPTT` + دقة `T=32` + أخطاء الحشو والحزم) |

---

## المهام التطبيقية المطلوبة (25 دقيقة)

### المهمة 1 — مراجعة القناع وحزم التسلسلات وتدرج `BPTT` (8 دقائق)
افحص [`examples/rnn_gru_sequence.py`](examples/rnn_gru_sequence.py) وتأكد من فهمك العملي لما يلي:
1. لماذا يتغيّر كل من قيمة الخسارة واتجاه متجه التدرج عند إزالة `ignore_index=-100` رغم أن الرموز الحقيقية نفسها لم تتغير؟
2. كيف يضمن القيد $\bar{a}_t = \exp(-\Delta_t \odot A)$ داخل `SelectiveSSMBlock` عدم انفجار الحالة المخفية $h_t$ مهما طال التسلسل؟

### المهمة 2 — إكمال تحدي المتعلّم (`# TODO`) في الدفتر (12 دقيقة)
افتح [`notebook.ipynb`](notebook.ipynb) وانتقل إلى **القسم 3 (تحدي المتعلّم غير المحلول)** وأكمل دالة `masked_sequence_mean_pool(hidden_states, pad_mask)`:
1. حوّل القناع البولياني `pad_mask` من الشكل `(B, T)` إلى `(B, T, 1)` بنوع `hidden_states.dtype`.
2. صفّر مواقع الحشو عبر الضرب `hidden_states * mask_f` واجمع عبر بُعد الزمن `dim=1`.
3. اقسم على عدد الرموز الصالحة لكل عينة مع حماية `clamp(min=1.0)` وتأكّد من ثبات الناتج (`< 1e-6`) عند إطالة حشو الدفعة.

### المهمة 3 — تشغيل بوابة `pytest` وخيار التصدير `--out` (5 دقائق)
نفّذ الأمرين التاليين من داخل مجلد المحطة وتأكد من النجاح الكامل:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 examples/rnn_gru_sequence.py --out /tmp/sdc_t03_s08.png
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_sequence_models_checkpoint.py
```

---

## قائمة التحقق الذاتي قبل الانتقال

- [ ] بناء `collate_fn` ديناميكي يجمع دفعات متغيرة الطول مع `ignore_index=-100` و`pack_padded_sequence`.
- [ ] تشخيص تلاشي تدرج `BPTT` عبر `Autograd` وفهم دور بوابات `GRU/LSTM` وتكرار `Selective SSM`.
- [ ] إكمال تحدي المتعلّم `# TODO` في [`notebook.ipynb`](notebook.ipynb) واجتياز [`tests/test_sequence_models_checkpoint.py`](tests/test_sequence_models_checkpoint.py) بنسبة `100%`، ثم الانتقال إلى [**المحطة 09 — آلية الانتباه والمحولات**](../09-attention-and-transformers/README.md).

[العودة إلى صفحة المحطة](README.md)
