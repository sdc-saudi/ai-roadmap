[⬅️ المحطة السابقة](../../level-2-intermediate/10-analytical-project-workflow/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-segmentation-and-cohort-analysis/README.md)

---

# المحطة 11 — `Time series analysis` | تحليل السلاسل الزمنية

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saudi-Developers-Community/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/11-time-series-analysis/notebook.ipynb)

| البند | التفاصيل |
| :--- | :--- |
| **المسار** | علم البيانات والتحليل (`Data Science & Analytics`) |
| **المستوى** | المستوى المتقدم (`Advanced`) |
| **الوقت المتوقع** | 55 دقيقة (قراءة + تطبيق + واجب خفيف) |
| **المتطلب السابق** | [المحطة 10 — منهجية إدارة المشاريع التحليلية](../../level-2-intermediate/10-analytical-project-workflow/README.md) |
| **ملف التطبيق** | [`notebook.ipynb`](notebook.ipynb) · [`examples/time_series_decomposition.py`](examples/time_series_decomposition.py) |
| **الواجب الخفيف** | [`assignment.md`](assignment.md) |

---

## 1. نبذة وأهمية الموضوع

مقارنة أرقام الأسبوع الحالي بالأسبوع الماضي فقط قد تضلل الإدارة بسبب **الموسمية (`Seasonality`)**؛ فارتفاع المبيعات في نهاية الشهر أو خلال المواسم ليس بالضرورة نمواً هيكلياً، وهبوطها بعد العيد قد لا يكون أزمة منتج.  
يفصل **تحليل السلاسل الزمنية** السلسلة إلى اتجاه عام (`Trend`) وموسمية متكررة (`Seasonal`) وبواقي (`Residual`) لكشف الشذوذ الحقيقي، مع تقييم التوقعات عبر **التحقق المتدحرج زمنياً (`Rolling-Origin Backtest`)** دون أي تسرب من المستقبل.

---

## 2. الأهداف العملية لهذه المحطة

بنهاية هذه المحطة تكون الحصيلة العملية:

1. استخراج **الاتجاه العام (`Trend`)** عبر المتوسطات المتحركة الممركزة وعزل **الموسمية** والمقارنة السنوية (`YoY`).
2. تطبيق **التفكيك الجمعي (`Additive Decomposition`)** ورصد الانحرافات الشاذة في البواقي (`|z| > 2.5`).
3. مقارنة نماذج خط الأساس (`Seasonal Naive`) مع **التنعيم الأسي المزدوج (`Double Exponential Smoothing`)**.
4. حماية التنبؤ من **تسرب المستقبل (`Time Leakage`)** باستخدام التقييم المتدحرج زمنياً عبر `MAE` و`MAPE`.

---

## 3. الشرح المفاهيمي والتقني المركز

### تفكيك السلسلة الزمنية والتقييم المتدحرج دون تسرب

```mermaid
flowchart LR
    TS["Raw Weekly Time Series"] --> MA["Centered Moving Average<br/>(Trend)"]
    MA --> SEA["Seasonal Pattern<br/>(52-Week Cycle)"]
    SEA --> RES["Residuals -> Z-Score<br/>Anomaly Detection"]
    TS --> BT["Rolling-Origin Backtest<br/>(Train[:t] -> Forecast[t])"]
    BT --> MET["MAE & MAPE Comparison"]
```

### متى نستخدم التفكيك الجمعي مقابل الضربي؟

| النموذج | المعادلة | متى يناسب بيانات الأعمال؟ |
| :--- | :--- | :--- |
| **التفكيك الجمعي (`Additive`)** | $Y_t = T_t + S_t + E_t$ | عندما يظل حجم التذبذب الموسمي ثابتاً نسبياً مع ارتفاع المتوسط |
| **التفكيك الضربي (`Multiplicative`)** | $Y_t = T_t \times S_t \times E_t$ | عندما تتضاعف قفزات المواسم بنسبة مئوية مع نمو حجم الشركة |

### أبرز الأخطاء الشائعة في الواقع (Common Pitfalls)

| الخطأ الشائع | أثره الفعلي | الحل الصحيح |
| :--- | :--- | :--- |
| تقسيم بيانات السلسلة الزمنية عشوائياً (`Random Train/Test Split`) | يتعلم النموذج من المستقبل وتظهر دقة وهمية تنهار في الإنتاج | استخدام تقسيم زمني صارم (`Train <= t` و`Test > t`) أو `Rolling Origin` |
| استخدام متوسط الشهر الماضي بدلاً من مقارنة الفترة المماثلة (`YoY`) | اعتبار التغير الموسمي المتكرر إنجازاً أو تراجعاً | حساب نسبة النمو السنوي (`YoY`) بجانب المتوسط المتحرك |

---

## 4. المصادر التعليمية المنتقاة

### أ) المصادر الأساسية
- [Data Analytics Specialization — DeepLearning.AI](https://www.deeplearning.ai/specializations/data-analytics) — المنهج التأسيسي والمتقدم لتحليل البيانات وSQL وتصميم التجارب وسرد القصص بالبيانات.
- [Microsoft Machine Learning for Beginners](https://learn.microsoft.com/en-us/shows/machine-learning-for-beginners/) — شروحات مرئية مبسطة للتعامل مع البيانات والإحصاء التطبيقي وبناء خط الأساس.

### ب) مصادر إضافية مختارة
- [Forecasting: Principles and Practice (Hyndman & Athanasopoulos)](https://otexts.com/fpp3/) — الكتاب المرجعي المجاني الأشهر في تحليل السلاسل الزمنية والتفكيك والتنبؤ.
- [NIST Engineering Statistics Handbook — Time Series](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) — شرح تطبيقي للمتوسطات المتحركة والتنعيم الأسي والتحقق من البواقي.


### ج) شروحات فيديو مختارة (YouTube)
- [freeCodeCamp.org — Time Series Forecasting in Python](https://www.youtube.com/watch?v=fxx_E0ojKrc) *(EN)* — *تفكيك السلاسل الزمنية وفهم الاتجاهات والموسمية.*
- [Alex The Analyst — Free Data Analyst Bootcamp (24h+)](https://www.youtube.com/watch?v=cnjhHZNJEDk) *(EN)* — *قياس النمو السنوي والمتوسطات المتحركة لمؤشرات الأعمال.*

---

## 5. التطبيق العملي (`notebook.ipynb` + `examples/`)

يولّد السكربت 104 أسابيع من الطلبات (اتجاه صاعد + دورة 52 أسبوعاً + طفرة في الأسبوع 78)، ويطبق التفكيك الجمعي وكشف الشذوذ في البواقي، ثم يجري `Rolling-Origin Backtest` بمكتبة Python القياسية.

1. التشغيل السحابي المباشر عبر **`Open in Colab`** أعلى الصفحة.
2. التشغيل المحلي للسكربت المستقل:
   ```bash
   python3 examples/time_series_decomposition.py
   ```

---

## 6. الواجب الخفيف (`assignment.md`)

- 📄 **[الواجب الخفيف — إضافة نموذج متوسط 4 أسابيع وحساب خطأ `RMSE` في التحقق المتدحرج (`Backtest`) (`assignment.md`)](assignment.md)**

---

## 7. مراجعة سريعة قبل الانتقال

- [ ] فصل الاتجاه والموسمية والبواقي وتفسير قفزات الشذوذ في البواقي.
- [ ] تطبيق التحقق المتدحرج زمنياً (`Rolling Origin`) بدلاً من التقسيم العشوائي.
- [ ] تشغيل [`notebook.ipynb`](notebook.ipynb) و[`examples/time_series_decomposition.py`](examples/time_series_decomposition.py) وإتمام [`assignment.md`](assignment.md).

---

[⬅️ المحطة السابقة](../../level-2-intermediate/10-analytical-project-workflow/README.md) · [📚 المستوى المتقدم](../README.md) · [🗺️ فهرس المسار](../../README.md) · [المحطة التالية ➡️](../12-segmentation-and-cohort-analysis/README.md)
