# الواجب الخفيف — `MCP concepts and servers` | مفاهيم وخوادم بروتوكول MCP

> **المدة المقترحة:** 20 دقيقة · **المستوى:** المستوى المتوسط (`Intermediate`)  
> **الهدف:** إضافة أداة ثانية ومورد جديد إلى خادم MCP والتحقق من قائمة الاكتشاف

---

## المطلوب تنفيذه (Task)

1. **الخطوة 1:** شغّل [`examples/mcp_jsonrpc_server.py`](examples/mcp_jsonrpc_server.py) وتفحّص استجابات JSON-RPC لكل مرحلة.
2. **الخطوة 2:** سجّل أداة جديدة باسم `list_recent_incidents` ومورداً جديداً بمسار `docs://runbooks/sev1-checklist` داخل `build_demo_server()`.
3. **الخطوة 3:** استدعِ كلاً من `tools/call` و`resources/read` و`resources/list` من `main()` وتحقق من النتائج.

---

## معايير النجاح والتحقق الذاتي (Self-Check)

- [ ] ظهور الأداتين في `tools/list` والموردين في `resources/list`.
- [ ] رجوع خطأ `-32602` عند طلب `resources/read` بمسار غير مسجل.
- [ ] نجاح التشغيل المحلي دون أخطاء:
  ```bash
  python3 examples/mcp_jsonrpc_server.py
  ```

---

<details>
<summary>💡 تلميحات مساعدة (اضغط للفتح عند الحاجة فقط)</summary>

1. استخدم `MCPTool(...)` و`MCPResource(...)` ثم استدعِ `srv.register_tool` و`srv.register_resource`.
2. تأكد من تضمين قائمة `required` داخل `input_schema` عند وجود معامل إلزامي.

</details>

---

[⬅️ العودة إلى صفحة المحطة](README.md)
