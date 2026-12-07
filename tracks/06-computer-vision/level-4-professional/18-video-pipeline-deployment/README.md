[⬅️ المحطة السابقة](../17-real-time-performance-profiling/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-privacy-and-vision-safety/README.md)

---

# المحطة 18 — `Video pipeline deployment` | نشر خطوط معالجة الفيديو

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/06-computer-vision/level-4-professional/18-video-pipeline-deployment/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | الرؤية الحاسوبية (`Computer Vision`) |
| **المستوى** | المستوى المحترف (`Professional`) |
| **الوقت المتوقع** | 50 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 17 — قياس وتحليل الأداء في الوقت الحقيقي](../17-real-time-performance-profiling/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/bounded_video_pipeline.py`](examples/bounded_video_pipeline.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

عند ربط كاميرا تبث بمعدل `50 FPS` (إطار كل `20 ms`) بنموذج رؤية يعالج إطاراً كل `32 ms` (`~31 FPS`)، يؤدي استخدام رتل انتظار غير محدود (`Unbounded FIFO Queue`) إلى كارثة تشغيلية: يتراكم مئات الإطارات القديمة في الذاكرة، فينهار النظام بنفاد الذاكرة (`OOM`) أو يعرض نتائج متأخرة بعد ثوانٍ طويلة من الحدث!  
يحل **نشر خطوط الفيديو بالرتل المحدود (`Bounded Queue & Drop-Oldest Backpressure`)** هذه المشكلة بتخطي الإطارات القديمة وإبقاء المعالج متفرغاً لأحدث إطار حي بأقل تأخير طرفي ممكن.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. نمذجة فرق المعدلات بين منتِج الإطارات (`Camera Ingest`) والمستهلِك (`Vision Worker`).
2. مقارنة **الرتل غير المحدود (`Unbounded FIFO`)** أمام **الرتل المحدود بسياسة إسقاط الأقدم (`Bounded Drop-Oldest`)**.
3. قياس أقصى عمق للرتل، عدد الإطارات المتخطّاة (`Backpressure Skips`)، والتأخير الطرفي الأقصى (`Max End-to-End Lag`).
4. التحقق من ثبات التأخير الزمني وتفادي تضخم الذاكرة عند الازدحام.

---

## 3. الشرح المفاهيمي والتقني المركز

### إدارة الضغط الخلفي في خطوط الفيديو الحية

```mermaid
flowchart LR
    CAM["Camera Stream (50 FPS / 20ms)"] --> Q["Bounded Queue<br/>(Max Size = 2)"]
    Q -- "Full" --> DROP["Drop Oldest Stale Frame<br/>Keep Freshest Frame"]
    Q -- "Ready" --> WRK["Vision Worker (32ms / Frame)"]
    WRK --> OUT["Fresh Low-Lag Telemetry"]
```

- **`Drop-Oldest` مقابل `Drop-Newest`:** في بث المراقبة أو القيادة، إسقاط الإطار **الأقدم** داخل الرتل يعني أننا نعالج أحدث لقطة وصلت من الكاميرا، بينما إسقاط الأحدث يجبر العامل على معالجة لقطات من الماضي!
- **استقرار الذاكرة (`Memory Safety`):** تقييد الرتل بحد أقصى `2` إطار يثبّت استهلاك الرام عند سقف معروف مهما امتد تشغيل الخادم لأسابيع.

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره في الإنتاج | كيف يتم تجنبه؟ |
| :--- | :--- | :--- |
| استخدام `queue.Queue()` بدون `maxsize` بين خيط الكاميرا وخيط النموذج | تضخم تدريجي للكمون (`Lag`) ثم نفاد ذاكرة الرام (`OOM`) | فرض `maxsize=1..3` مع سياسة حذف الأقدم عند الامتلاء |
| تشغيل فك ضغط الفيديو والاستدلال في خيط متسلسل واحد (`Single Thread`) | هدر دورات الكاميرا وضياع تداخل الإدخال والإخراج (`I/O`) مع الحساب | فصل خيط القراءة (`Reader`) عن عامل الاستدلال (`Worker`) برتل محدود |
| التخلص من الإطارات بصمت دون تسجيل عداد `skipped_frames` | تعذّر معرفة مدى الضغط الواقعي على الخدمة في المراقبة | تصدير قياس `queue_depth` و`skipped_frames` كسجلات قياس دائمة |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [fast.ai Practical Deep Learning for Coders](https://course.fast.ai/) — مبادئ تحويل النماذج من تشغيل دفعي لخدمات متصلة.
- [Deep Learning Specialization](https://www.deeplearning.ai/specializations/deep-learning) — تنظيم تدفق البيانات والتعامل مع التزامن في الاستدلال.
- [PyTorch for Deep Learning](https://www.deeplearning.ai/courses/pytorch-for-deep-learning) — فصل مراحل القراءة والمعالجة والاستدلال لرفع الكفاءة.

### ب) مصادر إضافية مختارة
- [NVIDIA DeepStream SDK — Pipeline Architecture](https://docs.nvidia.com/metropolis/deepstream/dev-guide/) — المرجع الصناعي لتصميم خطوط معالجة الفيديو متعددة التدفقات.
- [Python Standard Library — `queue` & Bounded Buffers](https://docs.python.org/3/library/queue.html) — التوثيق الرسمي لإدارة الأرتال والتزامن بين المنتِج والمستهلِك.


### ج) شروحات فيديو مختارة (YouTube)
- [Fullstack Yazan — Docker من الصفر حتى الاحتراف](https://www.youtube.com/watch?v=LxGKOm313IU) *(عربي)* — *تغليف خطوط معالجة الفيديو وتشغيلها داخل حاويات موثوقة.*
- [freeCodeCamp.org — Docker Tutorial for Beginners (DevOps Course)](https://www.youtube.com/watch?v=fqMOX6JJhGo) *(EN)* — *إدارة الحاويات والخدمات المستمرة لبث الفيديو.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يحاكي التطبيق بث كاميرا بمعدل `50 FPS` أمام معالج يعمل بمعدل `~31 FPS` على `30` إطاراً؛ ويبرهن كيف يتضخم التأخير في الرتل غير المحدود لأكثر من `300 ms` بينما يبقى مقيداً تحت `120 ms` وبعمق رتل `<= 2` في الرتل المحدود.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/bounded_video_pipeline.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — اختبار سياسة تخطي الأقدم مقابل تخطي الأحدث وحساب متوسط التأخير (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] التمييز بين أثر الرتل غير المحدود والرتل المحدود على استهلاك الذاكرة وحداثة الإطار.
- [ ] اختيار سياسة `drop_oldest` في البث الحي لحماية زمن الاستجابة الفعلي.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/bounded_video_pipeline.py`](examples/bounded_video_pipeline.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../17-real-time-performance-profiling/README.md) · [📚 المستوى المحترف](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../19-privacy-and-vision-safety/README.md)
