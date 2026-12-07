# الواجب الخفيف — `Pose estimation and action recognition` | تقدير وضعية الجسم والتعرف على الأفعال

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المتقدم (`Advanced`)  
> **الهدف:** إضافة فحص ثبات طول العظم (`Bone Length Consistency`) وعدّاد تكرارات ثني الذراع (`Bicep Curl Counter`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/pose_angles_and_actions.py`](examples/pose_angles_and_actions.py) ولاحظ زوايا الركبة والمرفق في كل إطار.
2. **الخطوة 2:** أضف دالة `is_valid_skeleton(frame, min_bone_px=15.0)` تتحقق أن طول الفخذ (`hip -> knee`) والساعد (`elbow -> wrist`) لا يقلان عن `min_bone_px`.
3. **الخطوة 3:** أنشئ دالة `count_curl_reps(sequence)` تعدّ تكراراً واحداً كلما هبطت `elbow_angle < 65°` ثم عادت إلى `elbow_angle > 145°`.
4. **الخطوة 4:** اختبر الدالة على سلسلة من `5` إطارات تمثل تكرارين كاملين وتأكد من صحة العداد.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ترفض `is_valid_skeleton` الإطارات المنهارة ذات العظام شديدة القصر (`< 15 px`).
- [ ] يعيد `count_curl_reps` القيمة `2` على السلسلة الاختبارية دون تأثر باهتزاز طفيف.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/pose_angles_and_actions.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. احسب طول أي عظم بالمسافة الإقليدية `math.hypot(p1[0] - p2[0], p1[1] - p2[1])`.
2. استخدم نفس نمط `in_curl` المنطقي (Hysteresis) بين العتبتين `< 65°` و`> 145°`.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
