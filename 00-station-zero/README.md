<!-- AUTO-GENERATED FROM curriculum.yaml — DO NOT EDIT DIRECTLY. Run: python3 scripts/sync_indexes.py -->
[🏠 الرئيسية](../README.md) · [🚀 ابدأ هنا](../START-HERE.md) · [✅ متتبع التقدم](../PROGRESS-TRACKER.md) · [🎓 الشهادات](../CERTIFICATIONS.md)

---

# محطة صفر — المهارات الأساسية المشتركة
### Station Zero — Shared Foundational Skills

> المهارات الأساسية المشتركة بين المسارات؛ ليست جميعها مطلوبة في كل مسار، وقد رُتّبت من الأساس إلى ما يليه بحسب الحاجة إليها.

---

## تقييم سريع قبل البدء: الوحدات المطلوبة لكل مسار

| المعيار | الوحدة المناسبة في محطة صفر |
| :--- | :--- |
| إعداد البيئات الافتراضية (`venv` / `uv`) وأساسيات Linux وColab | `01` بيئات التطوير |
| كتابة دوال Python مع `Type Hints` وإدارة الحزم | `02` لغة بايثون |
| إنشاء الفروع وحفظ التعديلات وفتح Pull Requests عبر GitHub | `03` Git & GitHub |
| كتابة ملف `README` واضح وتوثيق متطلبات إعادة التشغيل | `04` التوثيق والكتابة التقنية |
| التفريق العملي بين AI وML وDL ودورة حياة النظام | `05` أساسيات الذكاء الاصطناعي |
| حماية الخصوصية وقياس التحيز وأمن تطبيقات النماذج اللغوية | `06` الذكاء الاصطناعي المسؤول والأمن |
| التعامل مع REST APIs وJSON والمصادقة (لمسارات التطبيق `01`، `05`، `08`) | `07` APIs & JSON |
| تحليل البيانات والرسوم البيانية وSQL (لمسارات البيانات `02` و`07`) | `08` · `09` · `10` (حسب الحاجة) |
| الجبر الخطي والتفاضل والتحسين والاحتمالات ونظرية المعلومات (لمسارات `01`–`07`) | `11` · `12` · `13` (الأساس الرياضي) |

---

## إلزامية لجميع المسارات — *Mandatory for All Tracks*

| # | الوحدة | المهارات الأساسية | الصيغة | المدة | المصدر الأساسي | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :--- | :-: | :---: |
| 01 | [بيئات التطوير — **Development environments**](01-development-environments/README.md) | `uv`, `pyproject.toml`, `virtualenv`, `dotenv-validation`, `linux-cli` | Hands-on Lab | 90د | [uv — Modern Python Environment & Package Manager](https://docs.astral.sh/uv/) · [uv Guides — Working on Projects](https://docs.astral.sh/uv/guides/projects/) · [Python Official Tutorial — Virtual Environments](https://docs.python.org/3/tutorial/venv.html) | Lab | ✅ Verified Lab (T1) |
| 02 | [أساسيات لغة بايثون — **Python**](02-python/README.md) | `typing`, `dataclasses`, `generators`, `pyproject-packaging`, `pytest` | Colab Notebook | 150د | [Python Official Tutorial](https://docs.python.org/3/tutorial/) · [Python Typing Official Docs](https://docs.python.org/3/library/typing.html) · [Python Packaging Guide — Writing pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) · [pytest Official Documentation](https://docs.pytest.org/en/stable/getting-started.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/02-python/notebook.ipynb) | ✅ Verified Lab (T1) |
| 03 | [التحكم بالإصدارات Git و GitHub — **Git & GitHub**](03-git-and-github/README.md) | `branching`, `merge-conflicts`, `gh-cli-pull-requests`, `secret-scanning` | Hands-on Lab | 105د | [Pro Git Book (v2)](https://git-scm.com/book/en/v2) · [GitHub CLI (gh) Manual](https://cli.github.com/manual/) · [GitHub Docs — Pull Requests & Collaboration](https://docs.github.com/en/pull-requests) · [GitHub Docs — About Push Protection](https://docs.github.com/en/code-security/concepts/secret-security/push-protection) | Lab | ✅ Verified Lab (T1) |
| 04 | [التوثيق والكتابة التقنية — **Documentation & technical writing**](04-documentation-and-technical-writing/README.md) | `reproducible-readme`, `diataxis`, `adr-design-notes`, `ai-model-cards` | Hands-on Lab | 75د | [Google Technical Writing Courses](https://developers.google.com/tech-writing) · [Diátaxis — Technical Documentation Framework](https://diataxis.fr/) · [Architecture Decision Records (ADRs)](https://adr.github.io/) · [Hugging Face — Model Cards Guide](https://huggingface.co/docs/hub/en/model-cards) | Lab | ✅ Verified Lab (T1) |
| 05 | [أساسيات الذكاء الاصطناعي — **AI fundamentals**](05-ai-fundamentals/README.md) | `ai-vs-ml-vs-dl-vs-genai`, `naive-bayes-baseline`, `stratified-eval-metrics`, `confusion-matrix`, `ai-lifecycle` | Colab Notebook | 90د | [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) · [Google — Introduction to ML Problem Framing](https://developers.google.com/machine-learning/problem-framing) · [Rules of Machine Learning (Google)](https://developers.google.com/machine-learning/guides/rules-of-ml) · [Anthropic Engineering — Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/05-ai-fundamentals/notebook.ipynb) | ✅ Verified Lab (T1) |
| 06 | [الذكاء الاصطناعي المسؤول والأمن — **Responsible AI & security**](06-responsible-ai-and-security/README.md) | `pii-secret-redaction`, `fairness-disparate-impact`, `saudi-pdpl-sdaia`, `owasp-llm-2025`, `prompt-injection-defense` | Colab Notebook | 90د | [OWASP Top 10 for LLM Applications (2025)](https://genai.owasp.org/llm-top-10/) · [SDAIA — بوابة الذكاء الاصطناعي والأخلاقيات (سدايا)](https://sdaia.gov.sa/ar/SDAIA/about/Pages/AboutAI.aspx) · [NIST AI Risk Management Framework (AI RMF)](https://www.nist.gov/itl/ai-risk-management-framework) · [Microsoft Presidio — PII Detection & Anonymization](https://microsoft.github.io/presidio/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/06-responsible-ai-and-security/notebook.ipynb) | ✅ Verified Lab (T1) |

## إلزامية لمسارات التطبيق — *Mandatory for Applied Tracks*

| # | الوحدة | المهارات الأساسية | الصيغة | المدة | المصدر الأساسي | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :--- | :-: | :---: |
| 07 | [واجهات البرمجة و JSON — **APIs & JSON**](07-apis-and-json/README.md) | `http-rest-contracts`, `httpx-retries-backoff`, `pydantic-v2-strict-validation`, `utf8-arabic-json`, `error-handling` | Colab Notebook | 105د | [MDN Web Docs — An Overview of HTTP](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Overview) · [MDN Web Docs — HTTP Response Status Codes](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status) · [HTTPX Official Quickstart](https://www.python-httpx.org/quickstart/) · [Pydantic v2 — Strict Mode Validation](https://pydantic.dev/docs/validation/latest/concepts/strict_mode/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/07-apis-and-json/notebook.ipynb) | ✅ Verified Lab (T1) |

## حسب الحاجة — *As Needed*

| # | الوحدة | المهارات الأساسية | الصيغة | المدة | المصدر الأساسي | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :--- | :-: | :---: |
| 08 | [التعامل مع البيانات باستخدام NumPy وPandas — **NumPy & Pandas**](08-numpy-and-pandas/README.md) | `numpy-vectorization`, `cosine-similarity`, `pandas-cleaning-imputation`, `pyarrow-polars-awareness`, `vectorized-kpis` | Colab Notebook | 135د | [NumPy — Absolute Basics for Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html) · [Pandas — 10 Minutes to Pandas](https://pandas.pydata.org/docs/user_guide/10min.html) · [Pandas — PyArrow Functionality](https://pandas.pydata.org/docs/user_guide/pyarrow.html) · [Polars User Guide](https://docs.pola.rs/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/08-numpy-and-pandas/notebook.ipynb) | ✅ Verified Lab (T1) |
| 09 | [قواعد البيانات و SQL — **SQL & databases**](09-sql-and-databases/README.md) | `relational-schema-fk`, `joins-anti-joins`, `ctes-window-functions`, `parameterized-queries`, `explain-query-plan` | Colab Notebook | 135د | [PostgreSQL Official Tutorial](https://www.postgresql.org/docs/current/tutorial.html) · [SQLite SQL Language Reference](https://www.sqlite.org/lang.html) · [SQLite Foreign Key Support (PRAGMA foreign_keys)](https://www.sqlite.org/foreignkeys.html) · [SQLite EXPLAIN QUERY PLAN](https://www.sqlite.org/eqp.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/09-sql-and-databases/notebook.ipynb) | ✅ Verified Lab (T1) |
| 10 | [تصوير البيانات — **Data visualization**](10-data-visualization/README.md) | `matplotlib-oo-api`, `visual-diagnostics`, `chart-makeover`, `tail-vs-outliers`, `cli-headless-export` | Colab Notebook | 105د | [Matplotlib Official Tutorials](https://matplotlib.org/stable/tutorials/index.html) · [Matplotlib — Quick Start Guide (OO API)](https://matplotlib.org/stable/users/explain/quick_start.html) · [Matplotlib — Choosing Colormaps (Colorblind-Safe)](https://matplotlib.org/stable/users/explain/colors/colormaps.html) · [From Data to Viz — Chart Decision Tree](https://www.data-to-viz.com/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/10-data-visualization/notebook.ipynb) | ✅ Verified Lab (T1) |

## الأساس الرياضي للذكاء الاصطناعي — *Mathematical Foundations for AI*

| # | الوحدة | المهارات الأساسية | الصيغة | المدة | المصدر الأساسي | Colab | الحالة |
| :-: | :--- | :--- | :--- | :-: | :--- | :-: | :---: |
| 11 | [الجبر الخطي للذكاء الاصطناعي — **Linear algebra for AI**](11-linear-algebra-for-ai/README.md) | `vectors-l1-l2-norms`, `cosine-similarity-embeddings`, `matrix-shapes-broadcasting`, `orthogonal-projections`, `svd-pca-low-rank` | Colab Notebook | 150د | [Mathematics for Machine Learning (Open-Access Book)](https://mml-book.github.io/) · [NumPy Linear Algebra Reference (numpy.linalg)](https://numpy.org/doc/stable/reference/routines.linalg.html) · [NumPy Broadcasting Official Guide](https://numpy.org/doc/stable/user/basics.broadcasting.html) · [Dive into Deep Learning — Linear Algebra](https://d2l.ai/chapter_preliminaries/linear-algebra.html) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/11-linear-algebra-for-ai/notebook.ipynb) | ✅ Verified Lab (T1) |
| 12 | [التفاضل والتدرجات والتحسين — **Calculus, gradients & optimization**](12-calculus-and-optimization/README.md) | `partial-derivatives-gradients`, `jacobians-chain-rule-backprop`, `finite-difference-gradcheck`, `saddle-points-conditioning`, `sgd-momentum-adamw` | Colab Notebook | 150د | [Dive into Deep Learning — Calculus & Gradients](https://d2l.ai/chapter_preliminaries/calculus.html) · [Dive into Deep Learning — Optimization Algorithms](https://d2l.ai/chapter_optimization/index.html) · [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/) · [Stanford CS231n — Optimization & Gradient Checks](https://cs231n.github.io/optimization-1/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/12-calculus-and-optimization/notebook.ipynb) | ✅ Verified Lab (T1) |
| 13 | [الاحتمالات والإحصاء ونظرية المعلومات — **Probability, statistics & information theory**](13-probability-statistics-and-info-theory/README.md) | `bernoulli-normal-gamma-tails`, `bayes-mle-map`, `student-t-bootstrap-ci`, `entropy-cross-entropy-kl`, `llm-perplexity-regularization` | Colab Notebook | 150د | [Seeing Theory — Visual Probability & Statistics (Brown)](https://seeing-theory.brown.edu/) · [SciPy Statistical Functions (scipy.stats)](https://docs.scipy.org/doc/scipy/reference/stats.html) · [Dive into Deep Learning — Information Theory](https://d2l.ai/chapter_appendix-mathematics-for-deep-learning/information-theory.html) · [Visual Information Theory (Christopher Olah)](https://colah.github.io/posts/2015-09-Visual-Information/) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sdc-saudi/ai-roadmap/blob/main/00-station-zero/13-probability-statistics-and-info-theory/notebook.ipynb) | ✅ Verified Lab (T1) |

---

## الخطوة التالية بعد محطة صفر

عند إتمام الوحدات المطلوبة لمسارك، عُد إلى [البوابة الرئيسية](../README.md#جدول-المسارات-الثمانية) واختر المسار التخصصي المناسب لهدفك.
