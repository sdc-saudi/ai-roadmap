# Starter Kit — Transfer-Learn CNN or Transformer

نواة مشروع المستوى المتوسط لمقارنة استراتيجيات نقل التعلّم على مهام ذات بيانات محدودة.

## التشغيل السريع

```bash
python3 transfer_pipeline.py
```

## خطوات التوسيع المقترحة
1. أضف طبقة `LayerNorm` بين مخرجات العمود الفقري ورأس التصنيف وقِس أثرها على الاستقرار.
2. قِس دقة مهمة المصدر قبل وبعد الضبط للتأكد من غياب النسيان الكارثي (`Catastrophic Forgetting`).
3. نفّذ النسخة الموازية باستخدام `PyTorch + torchvision / HuggingFace` داخل دفتر Colab كامتداد عملي.
