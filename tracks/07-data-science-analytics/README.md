<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../../README.md) · [🚀 ابدأ هنا](../../START-HERE.md) · [🧭 محطة صفر](../../00-station-zero/README.md) · [✅ متتبع التقدم](../../PROGRESS-TRACKER.md) · [🎓 الشهادات](../../CERTIFICATIONS.md)

---

# المسار 07 — علم البيانات والتحليل | Data Science & Analytics

> تحويل البيانات الخام إلى قرارات أعمال واضحة عبر SQL وبايثون وتصميم التجارب (A/B Testing) والسرد القصصي بالبيانات وحوكمة المؤشرات.

| البند | التفاصيل |
| :--- | :--- |
| **المتطلب المسبق (قبل البدء)** | `Python + SQL + NumPy/Viz + Probability & Stats (13)` *(راجع [محطة صفر](../../00-station-zero/README.md) عند الحاجة)* |
| **إجمالي المحطات** | `20` محطة عبر `4` مستويات |
| **مشاريع المستويات** | `4` مشاريع تطبيقية (مشروع في نهاية كل مستوى) |
| **حالة المسار** | ✅ متاح بالكامل |
| **نسخة الخريطة** | [تحميل الخريطة بصيغة PDF](../../docs/SDC_AI_Roadmaps_WideRoad_Final.pdf) |

---

## خريطة التدرج عبر المستويات

```mermaid
flowchart LR
    PRE["قبل البدء: Python + SQL + NumPy/Viz + Probability & Stats (13)"] --> L1["المستوى 1: المستوى المبتدئ (5 محطات + مشروع)"]
    L1 --> L2["المستوى 2: المستوى المتوسط (5 محطات + مشروع)"]
    L2 --> L3["المستوى 3: المستوى المتقدم (5 محطات + مشروع)"]
    L3 --> L4["المستوى 4: المستوى المحترف (5 محطات + مشروع)"]
    L4 --> NEXT["المسارات التالية"]
```

---

## 1. المستوى المبتدئ — *Beginner*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [صياغة أسئلة البيانات ومؤشرات الأداء (KPIs) — **Data questions and KPIs**](level-1-beginner/01-data-questions-and-kpis/README.md) | Colab Notebook | 60د | [Amplitude — North Star Playbook](https://amplitude.com/books/north-star) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/01-data-questions-and-kpis/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 02 | [التحليل باستخدام SQL — **SQL analytics**](level-1-beginner/02-sql-analytics/README.md) | Colab Notebook | 120د | [SQLite Official Documentation — Query Language](https://www.sqlite.org/lang.html) · [PostgreSQL Official Tutorial](https://www.postgresql.org/docs/current/tutorial.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/02-sql-analytics/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 03 | [تنظيف البيانات وتوصيفها — **Data cleaning and profiling**](level-1-beginner/03-data-cleaning-and-profiling/README.md) | Colab Notebook | 120د | [Python `csv` & `datetime` Official Documentation](https://docs.python.org/3/library/csv.html) · [Pandas — 10 Minutes to Pandas](https://pandas.pydata.org/docs/user_guide/10min.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/03-data-cleaning-and-profiling/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 04 | [التحليل الاستكشافي وتصوير البيانات — **EDA and visualization**](level-1-beginner/04-eda-and-visualization/README.md) | Colab Notebook | 120د | [The Data Visualisation Catalogue](https://datavizcatalogue.com/) · [Seaborn User Guide & Tutorial](https://seaborn.pydata.org/tutorial.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/04-eda-and-visualization/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 05 | [تطبيق الإحصاء الوصفي — **Descriptive statistics application**](level-1-beginner/05-descriptive-statistics-application/README.md) | Colab Notebook | 90د | [NIST Engineering Statistics Handbook — EDA Measures](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35.htm) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-1-beginner/05-descriptive-statistics-application/notebook.ipynb) | 🔧 قيد الترقية (T2) |

> 🏁 **مشروع المستوى المبتدئ:** [تقرير تحليل استكشافي ولوحة مؤشرات — **EDA report and dashboard**](level-1-beginner/project-eda-report-and-dashboard/README.md) (`7س` · 🔧 قيد الترقية (T2))  
> 🎓 **الشهادة المقترحة:** [IBM SkillsBuild Data Analytics Credential](https://skillsbuild.org/) (✅ موثّقة)

---

## 2. المستوى المتوسط — *Intermediate*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 06 | [تصميم لوحات المؤشرات وذكاء الأعمال (BI) — **Dashboard design and BI**](level-2-intermediate/06-dashboard-design-and-bi/README.md) | Colab Notebook | 120د | [Microsoft Learn — Power BI Fundamentals](https://learn.microsoft.com/en-us/power-bi/fundamentals/power-bi-overview) · [From Data to Viz — Visual Design Guide](https://www.data-to-viz.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/06-dashboard-design-and-bi/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 07 | [تصميم التجارب واختبارات A/B — **Experiment design and A/B testing**](level-2-intermediate/07-experiment-design-and-ab-testing/README.md) | Colab Notebook | 150د | [Evan Miller — Sample Size Calculator for A/B Testing](https://www.evanmiller.org/ab-testing/sample-size.html) · [The Effect — Open-Access Experimentation Guide](https://theeffectbook.net/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/07-experiment-design-and-ab-testing/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 08 | [تطبيق الاستدلال الإحصائي — **Statistical inference application**](level-2-intermediate/08-statistical-inference-application/README.md) | Colab Notebook | 150د | [Seeing Theory — Frequentist Inference](https://seeing-theory.brown.edu/frequentist-inference/index.html) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/08-statistical-inference-application/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 09 | [سرد القصص بالبيانات — **Data storytelling**](level-2-intermediate/09-data-storytelling/README.md) | Colab Notebook | 60د | [Data Visualization Society — Nightingale](https://www.datavisualizationsociety.org/) · [Financial Times — Visual Vocabulary](https://ft-interactive.github.io/visual-vocabulary/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/09-data-storytelling/notebook.ipynb) | 🔧 قيد الترقية (T3) |
| 10 | [منهجية إدارة المشاريع التحليلية — **Analytical project workflow**](level-2-intermediate/10-analytical-project-workflow/README.md) | Colab Notebook | 90د | [Cookiecutter Data Science — Project Structure](https://cookiecutter-data-science.drivendata.org/) · [Pandas — 10 Minutes to Pandas](https://pandas.pydata.org/docs/user_guide/10min.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-2-intermediate/10-analytical-project-workflow/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتوسط:** [تحليل اختبارات A/B ومؤشرات الأداء — **A/B testing and KPI analysis**](level-2-intermediate/project-ab-testing-and-kpi-analysis/README.md) (`10س` · 🔧 قيد الترقية (T2))  
> 🎓 **الشهادة المقترحة:** [Google Data Analytics Professional Certificate](https://www.coursera.org/professional-certificates/google-data-analytics) (✅ موثّقة)

---

## 3. المستوى المتقدم — *Advanced*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [تحليل السلاسل الزمنية — **Time series analysis**](level-3-advanced/11-time-series-analysis/README.md) | Colab Notebook | 180د | [NIST Engineering Statistics Handbook — Time Series](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc4.htm) · [ISLP — An Introduction to Statistical Learning (Python)](https://www.statlearning.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/11-time-series-analysis/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |
| 12 | [التجزئة وتحليل المجموعات (Cohort Analysis) — **Segmentation and cohort analysis**](level-3-advanced/12-segmentation-and-cohort-analysis/README.md) | Colab Notebook | 120د | [Amplitude — Mastering Cohort Analysis](https://amplitude.com/blog/cohort-analysis) · [PostHog — Cohort & Retention Documentation](https://posthog.com/docs/data/cohorts) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/12-segmentation-and-cohort-analysis/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 13 | [التفكير السببي في التحليلات — **Causal reasoning for analytics**](level-3-advanced/13-causal-reasoning-for-analytics/README.md) | Colab Notebook | 180د | [The Effect — An Introduction to Research Design and Causality](https://theeffectbook.net/) · [Python Causality Handbook — Matheus Facure](https://matheusfacure.github.io/python-causality-handbook/landing-page.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/13-causal-reasoning-for-analytics/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 14 | [SQL المتقدمة ونمذجة البيانات — **Advanced SQL and data modeling**](level-3-advanced/14-advanced-sql-and-data-modeling/README.md) | Colab Notebook | 180د | [SQLite Official Documentation — Window Functions](https://www.sqlite.org/windowfunctions.html) · [SQLite SQL Language Reference](https://www.sqlite.org/lang.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/14-advanced-sql-and-data-modeling/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 15 | [جودة البيانات وتتبع مصدرها (Lineage) — **Data quality and lineage**](level-3-advanced/15-data-quality-and-lineage/README.md) | Colab Notebook | 120د | [OpenLineage — Open Standard for Data Lineage](https://openlineage.io/docs/) · [dbt Developer Hub — Best Practices](https://docs.getdbt.com/best-practices) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-3-advanced/15-data-quality-and-lineage/notebook.ipynb) | 🔧 قيد الترقية (T3) |

> 🏁 **مشروع المستوى المتقدم:** [تحليل المجموعات أو التنبؤ بالسلاسل الزمنية — **Cohort or forecasting analysis**](level-3-advanced/project-cohort-or-forecasting-analysis/README.md) (`12س` · 🔧 قيد الترقية (T2))  
> 🎓 **الشهادة المقترحة:** [Microsoft Certified: Power BI Data Analyst Associate (PL-300)](https://learn.microsoft.com/en-us/credentials/certifications/data-analyst-associate/) (✅ موثّقة)

---

## 4. المستوى المحترف — *Professional*

| # | المحطة | الصيغة | المدة | المصادر التعليمية | Colab | الحالة |
| :-: | :--- | :--- | :-: | :--- | :-: | :---: |
| 16 | [هندسة التحليلات وقابلية التكرار — **Analytics engineering and reproducibility**](level-4-professional/16-analytics-engineering-and-reproducibility/README.md) | Colab Notebook | 180د | [The Turing Way — Guide for Reproducible Research](https://book.the-turing-way.org/reproducible-research/reproducible-research) · [dbt Developer Hub — Best Practices](https://docs.getdbt.com/best-practices) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-4-professional/16-analytics-engineering-and-reproducibility/notebook.ipynb) | 🔧 قيد الترقية (T2) |
| 17 | [حوكمة مؤشرات الأداء — **Metrics governance**](level-4-professional/17-metrics-governance/README.md) | Case Study Worksheet | 90د | [dbt Semantic Layer & MetricFlow Overview](https://docs.getdbt.com/docs/build/about-metricflow) · [dbt Developer Hub — Best Practices](https://docs.getdbt.com/best-practices) | Worksheet | 🔧 قيد الترقية (T3) |
| 18 | [أطر اتخاذ القرار المبني على البيانات — **Decision frameworks**](level-4-professional/18-decision-frameworks/README.md) | Case Study Worksheet | 90د | [Intercom — RICE: Simple Prioritization for Product Managers](https://www.intercom.com/blog/rice-simple-prioritization-for-product-managers/) · [The Effect — Open-Access Research Design Guide](https://theeffectbook.net/) | Worksheet | 🔧 قيد الترقية (T3) |
| 19 | [التواصل مع أصحاب المصلحة — **Stakeholder communication**](level-4-professional/19-stakeholder-communication/README.md) | Case Study Worksheet | 60د | [Data-to-Viz — Caveats & Visual Integrity](https://www.data-to-viz.com/) · [Financial Times — Visual Vocabulary](https://ft-interactive.github.io/visual-vocabulary/) | Worksheet | 🔧 قيد الترقية (T3) |
| 20 | [منتج تحليلي متكامل — **End-to-end analytics product**](level-4-professional/20-end-to-end-analytics-product/README.md) | Colab Notebook | 180د | [dbt Labs — Production Analytics Engineering](https://docs.getdbt.com/best-practices) · [PostgreSQL Official Tutorial](https://www.postgresql.org/docs/current/tutorial.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/tracks/07-data-science-analytics/level-4-professional/20-end-to-end-analytics-product/notebook.ipynb) | ⚠️ قيد الإصلاح (T4) |

> 🏁 **مشروع المستوى المحترف:** [لوحة تحليلات تنفيذية مع تتبع مصدر البيانات — **Executive analytics dashboard with lineage**](level-4-professional/project-executive-analytics-dashboard-lineage/README.md) (`15س` · 🔧 قيد الترقية (T3))  
> 🎓 **الشهادة المقترحة:** [Google Advanced Data Analytics Certificate](https://www.coursera.org/professional-certificates/google-advanced-data-analytics) (✅ موثّقة)

---

## مسارات مقترحة للمتابعة بعد الإتمام

- [**المسار 02 — تعلّم الآلة (Machine Learning)**](../02-machine-learning/README.md) — بناء وتقييم وضبط نماذج تعلّم الآلة الخاضعة للإشراف وغير الخاضعة للإشراف، من صياغة المشكلة ومنع تسرب البيانات إلى الحوكمة والتحقق الإنتاجي.
- [**المسار 01 — هندسة الذكاء الاصطناعي (AI Engineering)**](../01-ai-engineering/README.md) — بناء أنظمة وتطبيقات ذكاء اصطناعي متكاملة من واجهات النماذج وخطوط الاسترجاع (RAG) إلى التقييم والمراقبة والتوسع الإنتاجي.
