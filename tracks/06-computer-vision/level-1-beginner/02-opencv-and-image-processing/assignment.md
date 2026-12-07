# الواجب الخفيف — `OpenCV and image processing` | مكتبة OpenCV ومعالجة الصور

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المبتدئ (`Beginner`)  
> **الهدف:** تنفيذ مرشح الوسيط (`Median Filter 3x3`) لإزالة ضوضاء الملح والفلفل واستخراج التدرج المورفولوجي (`Morphological Gradient`).

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/opencv_filters_and_morph.py`](examples/opencv_filters_and_morph.py) ولاحظ كيف أزال `morph_open` البقع الشاذة الثلاث.
2. **الخطوة 2:** أضف دالة `median_blur_3x3(img)` التي ترتب جيران النافذة `3×3` وتختار الوسيط (`sorted_vals[4]`) لمقارنة أثره مع `Gaussian Blur` على الحواف الحادة.
3. **الخطوة 3:** أضف دالة `morph_gradient(mask)` التي تحسب `dilate(mask) - erode(mask)` لاستخراج المحيط الخارجي للمربع.
4. **الخطوة 4:** تحقق من أن إجمالي بكسلات المحيط في `morph_gradient(opened)` يشكل إطاراً متصلاً حول المربع `10×10`.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] يزيل `median_blur_3x3` البقع الثلاث `(1,2)` و`(2,17)` و`(18,16)` تماماً مع بقاء حافة المربع حادة.
- [ ] تعيد `morph_gradient` قيمة `1` فقط على حدود المربع و`0` في المركز الداخلي `img[10][10]`.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/opencv_filters_and_morph.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `statistics.median(window)` أو `sorted(window)[len(window) // 2]` لحساب الوسيط.
2. للتدرج المورفولوجي:
   ```python
   d, e = morph_dilate(mask), morph_erode(mask)
   grad = [[d[y][x] - e[y][x] for x in range(len(mask[0]))] for y in range(len(mask))]
   ```

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
