[الرئيسية](../../../README.md) · [فهرس المسار](../README.md) · [المستوى التالي](../level-2-intermediate/README.md)

---

# المستوى الأول: المبتدئ — `Level 1: Beginner`

> **المسار:** النشر وعمليات التعلّم الآلي (`MLOps & AI Deployment`) · **المحطات:** `01`، `03` – `05` · **المشروع الختامي:** [`project-dockerized-model-api`](project-dockerized-model-api/README.md)

يرسّخ هذا المستوى الأساس الهندسي لنقل نماذج تعلّم الآلة من دفاتر التجارب إلى خدمات تشغيل حقيقية قابلة للتكرار: تشخيص لينكس وإشارة الإيقاف الرشيق `SIGTERM` وتغليف `uv` و`PEP 440`، وتقديم النماذج عبر واجهات `REST` باستخدام `FastAPI` و`ONNX Runtime` ومقاييس `Prometheus`، وبناء حاويات `Docker` متعددة المراحل باستخدام `uv`، وتطبيق هرم اختبارات تعلّم الآلة وقابلية التكرار.

---

## محطات المستوى ومشروعه الختامي

| # | المحطة | الصيغة | التطبيق العملي |
| :-: | :--- | :--- | :--- |
| **01** | [إشارات لينكس وتغليف uv وحزم بايثون — **Linux signals and uv packaging**](01-linux-signals-and-uv-packaging/README.md) | Hands-on Lab | [`linux_uv_ops.py`](01-linux-signals-and-uv-packaging/examples/linux_uv_ops.py) |
| **03** | [تقديم النماذج عبر REST و FastAPI — **REST serving and FastAPI**](03-rest-serving-and-fastapi/README.md) | Colab Notebook | [`onnx_serving_api.py`](03-rest-serving-and-fastapi/examples/onnx_serving_api.py) |
| **04** | [أساسيات الحاويات Docker — **Docker fundamentals**](04-docker-fundamentals/README.md) | Hands-on Lab | [`Dockerfile`](04-docker-fundamentals/examples/Dockerfile) · [`dockerfile_linter.py`](04-docker-fundamentals/examples/dockerfile_linter.py) |
| **05** | [الاختبارات وقابلية التكرار — **Testing and reproducibility**](05-testing-and-reproducibility/README.md) | Colab Notebook | [`ml_test_pyramid.py`](05-testing-and-reproducibility/examples/ml_test_pyramid.py) |
| **المشروع** | [**مشروع المستوى: واجهة برمجة لنموذج داخل حاوية Docker — Dockerized model API**](project-dockerized-model-api/README.md) | Capstone Project | [`starter/model_api.py`](project-dockerized-model-api/starter/model_api.py) |

---

[العودة إلى فهرس المسار](../README.md) · [ابدأ بالمحطة 01](01-linux-signals-and-uv-packaging/README.md)
