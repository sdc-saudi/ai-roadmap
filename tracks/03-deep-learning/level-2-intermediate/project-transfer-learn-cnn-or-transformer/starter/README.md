# حزمة البداية — `Transfer-learn CNN or transformer`

حزمة `PyTorch` معيارية (`dl_transfer_pkg`) لمشروع المستوى المتوسط تُجري مقارنة عادلة بين ثلاث شبكات أساسية (`Backbones`) تحت ميزانية معاملات متكافئة (`~8.0k–8.4k` معامل لكل شبكة أساسية):
1. `Conv1dResidualBackbone`: مستخرج ميزات التفافي متبقٍ مع كتلة عمقية قابلة للفصل على نمط `ConvNeXt`.
2. `GRUPackedBackbone`: مستخرج تسلسلات تكراري يستخدم `pack_padded_sequence` و`pad_packed_sequence` مع تجميع مقنّع.
3. `RoPEAttentionBackbone`: مستخرج انتباه ذاتي حديث يجمع بين `Pre-Norm nn.RMSNorm` و`RoPE` و`F.scaled_dot_product_attention` و`SwiGLU`.

تُدرَّب كل شبكة أساسية على مجال مصدري متغير الطول، وتُحفظ أوزانها بصيغة `SafeTensors` مع بصمة `SHA-256`، ثم تُكيّف على مجال مستهدف شحيح بمقارنة: التدريب من الصفر (`Scratch`) مقابل المرحلة الأولى المجمّدة (`Frozen Linear Probe` مع `BatchNorm.eval()`) مقابل المرحلة الثانية ذات معدلات التعلّم التفاضلية (`Differential-LR Fine-Tuning`)، وتُختتم بفحص `torch.amp.autocast(bfloat16)` وتصدير `ONNX` مع التحقق من التطابق في `ONNX Runtime` بدقة `< 1e-4`.

## بنية الحزمة

- `pyproject.toml` — تعريف الحزمة وتبعياتها (`torch` و`safetensors` و`onnxruntime` و`onnxscript` و`numpy` و`pydantic`) ومجموعة `dev` (`PEP 735`).
- `dl_transfer_pkg/dataset.py` — مولّد إشارات متغيرة الطول (`VariableLengthSignalDataset`) ودالة التجميع الديناميكي `pad_signal_collate_fn` و`DataLoader`.
- `dl_transfer_pkg/backbones.py` — المعماريات الثلاث المتكافئة الميزانية (`Conv1dResidualBackbone` و`GRUPackedBackbone` و`RoPEAttentionBackbone`) وغلاف `TransferModel`.
- `dl_transfer_pkg/transfer_and_export.py` — التدريب المسبق وحفظ `SafeTensors` والتكييف ثنائي المراحل مع `AdamW + LinearLR + clip_grad_norm_` وفحص `BF16` وتصدير `ONNX Runtime` وتقرير `Pydantic v2`.
- `dl_transfer_pkg/run_benchmark.py` — نقطة التشغيل الموحّدة من الطرفية مع خيارات `--report-json` و`--artifacts-dir`.

## التشغيل السريع

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 python3 dl_transfer_pkg/run_benchmark.py
```

ولتشغيل حزمة اختبارات القبول من مجلد المشروع الأب:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 pytest -v tests/test_capstone.py
```

## خطوات التطوير المقترحة لمعرض الأعمال

1. أضف مقارنة زمن استدلال `p95` بين `PyTorch CPU` و`ONNX Runtime` على دفعات بأطوال تسلسل متزايدة (`32` و`128` و`512`).
2. أضف تجربة تقليص حجم بيانات الهدف (`12` مقابل `24` مقابل `60` عينة) لرسم منحنى تفوّق نقل التعلّم مقابل التدريب من الصفر.
3. صدّر تقرير `TransferBenchmarkReport` عبر `--report-json` وأدرج ملف `.onnx` وملف `.safetensors` وبصمات `SHA-256` في سجل تجارب `CI`.

---

[العودة إلى صفحة المشروع](../README.md)
