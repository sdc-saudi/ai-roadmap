# الواجب التطبيقي — `GRPO RLVR & Test-Time Compute Scaling`

> **المدة المقترحة:** 35 دقيقة · **المستوى:** المحترف (`Professional`)  
> **الهدف:** قياس حساسية خوارزمية `GRPO` لمعامل كبح الانحراف $\beta$ (`kl_beta`) وحجم المجموعة $G$ (`group_size`)، وبناء سياسة توجيه ديناميكية لميزانية حوسبة وقت الاختبار (`Compute-Optimal Routing`).

---

## المطلوب تنفيذه (`Task`)

1. **الخطوة 1:** شغّل [`examples/grpo_and_test_time_compute.py`](examples/grpo_and_test_time_compute.py) وراقب كيف ترتفع المكافأة ومعدل اجتياز المتحقّق البرمجي مع بقاء تباعد `Schulman k3 KL` محصوراً دون انهيار.
2. **الخطوة 2:** اختبر تغيير `kl_beta` بين `0.0` (دون كبح) و`0.04` (الافتراضي) و`0.25` (كبح شديد)، ووثّق المقايضة بين سرعة صعود معدل النجاح وتباعد السياسة عن النموذج المرجعي $\pi_{\text{ref}}$.
3. **الخطوة 3:** أضف مهمة عربية جديدة من نوع `ast_expr` (مثل `قيّم التعبير ( 7 + 2 ) * 6`) وتأكد أن `safe_eval_ast_int` يقيّمها بدقة `54` بينما يرفض أي استدعاء دوال خبيث بإرجاع `None`.
4. **الخطوة 4:** أكمل خلية التحدي (`# TODO`) في [`notebook.ipynb`](notebook.ipynb) لحساب **كفاءة الدقة لكل ألف رمز (`Accuracy per 1k Test-Time Tokens`)** واختيار أصغر ميزانية $N^*$ تحقق دقة `Step-PRM >= 0.85`، ثم شغّل بوابة `pytest`.

---

## معايير النجاح والتحقق الذاتي (`Self-Check`)

- [ ] ارتفاع `final_mean_reward` و`final_pass_rate` بعد خطوات `GRPO` الحقيقية مع بقاء `0 < max_kl_k3 < 2.0`.
- [ ] رفض `safe_eval_ast_int` لأي تعبير يحتوي على استدعاء دوال أو استيراد وحدات دون استخدام `eval()`.
- [ ] تطابق صيغة `unbiased_pass_at_k` التوافيقية ورتابة منحنى `Pass@N` عبر $N \in \{1, 2, 4, 8, 16\}$.
- [ ] نجاح السكربت وبوابة الاختبارات محلياً دون اتصال أو تحذيرات:
  ```bash
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 python3 examples/grpo_and_test_time_compute.py
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TORCH_NUM_THREADS=1 HF_HUB_OFFLINE=1 pytest -v tests/test_grpo_checkpoint.py
  ```

---

## تحدٍ إضافي اختياري (`Stretch Goal`)

- اختبر تدريب `Qwen2.5-1.5B-Instruct` عبر `trl.GRPOTrainer` على `Colab T4 GPU` باستخدام `QLoRA (4-bit NF4)` ومتحقق رياضي بسيط (`GSM8K` أو مسائل حسابية عربية)، وقارن استهلاك الذاكرة بغياب شبكة الناقد (`Critic Model`) مقابل `PPO`.

---

[العودة إلى صفحة المحطة](README.md)
