# Starter Kit — Real-Time Vision Application

نواة تطبيق رؤية حاسوبية فوري متكامل يجمع: الرتل المحدود (`Drop-Oldest`)، التكميم المتماثل `INT8`، الكشف و`NMS`، تتبع `IoU`، طمس الخصوصية غير العكوس، وتقارير `p50/p95` وبوابة `SLO`.

## التشغيل السريع

```bash
python3 realtime_vision_app.py
```

## خطوات الإكمال الإنتاجي
1. اربط دالة `RealtimeVisionApp.process_stream()` بمصدر فيديو فعلي (`RTSP / Camera`) عبر خيط قراءة مستقل.
2. أضف تصدير مقاييس Prometheus/JSONL الدورية لمراقبة `queue_skips` و`p95_ms` لحظياً.
3. أرفق بطاقة النموذج وسياسة خصوصية `PDPL` في مستودع المشروع قبل نشر الحاوية.
