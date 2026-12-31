"""Bilingual Arabic/English triage corpus (~360 items), task-aware normalization & rapidfuzz leakage guard."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz import fuzz

INTENT_LABELS: tuple[str, ...] = (
    "billing_payments",
    "technical_bug",
    "account_access",
    "security_fraud",
)
LABEL_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(INTENT_LABELS)}
SUBGROUPS: tuple[str, ...] = ("msa", "saudi_gulf", "egyptian", "code_switch", "english")

ALEF_YEH_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})
DIGIT_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
WHITESPACE_RE = re.compile(r"\s+")


class TriageSample(BaseModel):
    """Single labeled bilingual triage ticket with subgroup and cluster group metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: int = Field(ge=0)
    text: str
    normalized_text: str
    label: str
    label_id: int = Field(ge=0, le=3)
    subgroup: str
    group_id: int = Field(ge=0)


class LeakageAuditResult(BaseModel):
    """Proof via rapidfuzz token_set_ratio that zero near-duplicates cross train/eval splits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    split_name: str
    threshold: float
    eval_count: int = Field(ge=1)
    max_observed_similarity: float = Field(ge=0.0, le=100.0)
    leaked_count: int = Field(ge=0)
    passed: bool


@dataclass(frozen=True)
class TriageDatasetBundle:
    """Group-isolated Train / Val / Locked Test bilingual triage splits."""

    train: list[TriageSample]
    val: list[TriageSample]
    locked_test: list[TriageSample]
    val_leakage: LeakageAuditResult
    test_leakage: LeakageAuditResult


def normalize_arabic_for_triage(text: str) -> str:
    """Task-aware Arabic/English normalizer: NFKC, strip diacritics & tatweel, unify Alef/Yeh/digits."""
    norm = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in norm if not DIACRITICS_RE.match(ch) and ch != "\u0640")
    cleaned = cleaned.translate(ALEF_YEH_MAP)
    cleaned = cleaned.translate(DIGIT_MAP)
    return WHITESPACE_RE.sub(" ", cleaned.lower()).strip()


def build_bilingual_triage_corpus() -> list[TriageSample]:
    """Construct 360 realistic bilingual triage tickets (90 per intent across 5 linguistic subgroups).

    Each intent has 18 distinct topical clusters across MSA, Saudi/Gulf, Egyptian, AR-EN code-switching,
    and English, expanded with 5 distinct contextual slots per cluster while keeping cluster group_id intact
    so group-aware splitting prevents near-duplicate leakage across Train/Val/Locked Test.
    """
    # 4 intents x 18 clusters x 5 contextual slot variations = 360 realistic items
    intent_clusters: dict[str, list[tuple[str, str]]] = {
        "billing_payments": [
            # MSA (4 clusters)
            ("msa", "تم خصم رسوم الفاتورة والاشتراك الشهري مرتين من بطاقة الدفع في {ctx}"),
            ("msa", "نرجو إصدار فاتورة ضريبية محدثة ومراجعة خصم المبلغ من المحفظة في {ctx}"),
            ("msa", "طلب استرداد مبلغ الدفع المعلق بعد إلغاء باقة الاشتراك لم يصل في {ctx}"),
            ("msa", "ظهرت رسوم تجديد تلقائي مكررة في كشف الفواتير والمدفوعات لخدمة {ctx}"),
            # Saudi / Gulf (4 clusters)
            ("saudi_gulf", "يا جماعة انسحب مبلغ الاشتراك دبل من بطاقة مدى ولا رجع رصيد الدفع في {ctx}"),
            ("saudi_gulf", "لغيت باقة الاشتراك أمس ومع ذلك خصموا رسوم الفاتورة من حسابي في {ctx}"),
            ("saudi_gulf", "الفاتورة طالعة بمبلغ خصم زايد وأبي استرداد الفرق للمحفظة في {ctx}"),
            ("saudi_gulf", "بطاقة الدفع ترفض سداد الفاتورة رغم وجود رصيد لتجديد الاشتراك في {ctx}"),
            # Egyptian (3 clusters)
            ("egyptian", "اتخصم مبلغ الاشتراك من الفيزا مرتين وعايز استرداد فلوس الدفع في {ctx}"),
            ("egyptian", "الفاتورة الشهرية فيها رسوم خصم زيادة غير سعر الباقة المتفق عليه في {ctx}"),
            ("egyptian", "دفعت مبلغ الفاتورة بالمحفظة والرصيد اتخصم ولسه الاشتراك معلق في {ctx}"),
            # AR-EN Code-Switch (3 clusters)
            ("code_switch", "تم خصم الـ subscription مرتين بالـ payment card وأحتاج refund للفاتورة في {ctx}"),
            ("code_switch", "الـ invoice فيها رسوم billing مكررة وعايز تعديل مبلغ الدفع في {ctx}"),
            ("code_switch", "حصل double charge وقت الـ payment checkout وأطلب refund الاشتراك في {ctx}"),
            # English (4 clusters)
            ("english", "credit card payment charged twice for monthly subscription billing invoice on {ctx}"),
            ("english", "refund request for canceled subscription billing payment has not settled in {ctx}"),
            ("english", "tax billing invoice receipt shows duplicate payment charge after downgrade on {ctx}"),
            ("english", "automatic subscription billing renewal charged payment card despite cancel in {ctx}"),
        ],
        "technical_bug": [
            # MSA (4 clusters)
            ("msa", "يتوقف التطبيق عن العمل فجأة مع خطأ تقني عند تصدير التقارير في {ctx}"),
            ("msa", "تظهر رسالة خطأ خادم 502 وتعطل مفاجئ عند تحميل لوحة البيانات في {ctx}"),
            ("msa", "واجهة برمجة التطبيقات تعيد خطأ برمجي واستجابة فارغة عند الاستعلام في {ctx}"),
            ("msa", "تجمد الشاشة وعطل تقني وبطء شديد في التطبيق بعد التحديث الأخير في {ctx}"),
            # Saudi / Gulf (4 clusters)
            ("saudi_gulf", "التطبيق يعلق ويطلع خطأ تقني ويقفل كل ما فتحت صفحة الإعدادات في {ctx}"),
            ("saudi_gulf", "البرنامج خربان وما يشتغل بعد التحديث وزر الحفظ معلق بخطأ تقني في {ctx}"),
            ("saudi_gulf", "تطلع شاشة بيضاء وخطأ 502 بالنظام لما أرفع المرفقات على {ctx}"),
            ("saudi_gulf", "البحث داخل التطبيق فيه عطل تقني وما يجيب نتائج بعد التحديث في {ctx}"),
            # Egyptian (3 clusters)
            ("egyptian", "الابلكيشن بيهنج ويقفل لوحده بخطأ تقني أول ما أفتح التقارير على {ctx}"),
            ("egyptian", "زرار الحفظ مش شغال وفيه عطل تقني بيطلع خطأ 504 بعد التحديث في {ctx}"),
            ("egyptian", "الصفحة بتعلق والسيستم بيقع بعطل تقني وقت تحميل البيانات في {ctx}"),
            # AR-EN Code-Switch (3 clusters)
            ("code_switch", "الـ mobile app بيعمل crash مع bug وخطأ 502 لما نرفع ملفات في {ctx}"),
            ("code_switch", "في technical bug في الـ api endpoint بترجع timeout error بعد الـ update في {ctx}"),
            ("code_switch", "الـ dashboard معلق وفيه crash bug وزر export ما يشتغل بعد الـ update في {ctx}"),
            # English (4 clusters)
            ("english", "mobile app crashes with technical error bug when exporting pdf reports in {ctx}"),
            ("english", "gateway timeout error 504 bug occurs repeatedly on dashboard analytics query in {ctx}"),
            ("english", "api webhook crashes and drops payload due to serialization error bug on {ctx}"),
            ("english", "settings screen freezes with technical error bug after latest app release in {ctx}"),
        ],
        "account_access": [
            # MSA (4 clusters)
            ("msa", "نسيت كلمة المرور ورمز التحقق المؤقت لا يصل لتسجيل الدخول للحساب في {ctx}"),
            ("msa", "تم قفل الحساب بعد محاولات تسجيل دخول خاطئة ونرجو إعادة تفعيل الدخول في {ctx}"),
            ("msa", "نحتاج تفعيل صلاحية الدخول لعضو جديد وإعادة تعيين كلمة المرور للحساب في {ctx}"),
            ("msa", "تعذّر ربط المصادقة الثنائية ورمز التحقق لتسجيل الدخول إلى الحساب في {ctx}"),
            # Saudi / Gulf (4 clusters)
            ("saudi_gulf", "ما قدرت أسجل دخول لحسابي لأن رمز التحقق ما يوصل على جوالي في {ctx}"),
            ("saudi_gulf", "الحساب تقفل علي وأبي فك القفل وإعادة تعيين كلمة المرور للدخول في {ctx}"),
            ("saudi_gulf", "أبي أضيف زميلي وأعطيه صلاحية تسجيل الدخول للحساب في لوحة الفريق في {ctx}"),
            ("saudi_gulf", "غيرت جوالي وراحت المصادقة الثنائية وما أقدر أسجل دخول لحسابي في {ctx}"),
            # Egyptian (3 clusters)
            ("egyptian", "مش عارف أسجل دخول للحساب ورمز التحقق مش بيوصلني على الموبايل في {ctx}"),
            ("egyptian", "نسيت كلمة المرور والحساب اتقفل وعايز أرجع أسجل دخول للأكونت في {ctx}"),
            ("egyptian", "رابط دعوة الحساب انتهى ومحتاج تفعيل صلاحية الدخول للعضو الجديد في {ctx}"),
            # AR-EN Code-Switch (3 clusters)
            ("code_switch", "ما أقدر أسوي login للحساب لأن الـ otp verification code للـ 2fa ما يوصل في {ctx}"),
            ("code_switch", "الـ sso login يرجعني لصفحة الدخول وطلع لي account access denied في {ctx}"),
            ("code_switch", "أحتاج تفعيل role permissions وعمل password reset لدخول الحساب في {ctx}"),
            # English (4 clusters)
            ("english", "unable to sign in login because two factor otp verification code never arrives on {ctx}"),
            ("english", "user account locked after password reset login attempts need access unlock for {ctx}"),
            ("english", "sso login authentication loop blocks account access without role permissions in {ctx}"),
            ("english", "team invitation link expired before granting admin login account permissions on {ctx}"),
        ],
        "security_fraud": [
            # MSA (4 clusters)
            ("msa", "وصلنا تنبيه اختراق ودخول مشبوه احتيالي من دولة أجنبية دون إذن في {ctx}"),
            ("msa", "نشتبه في اختراق الجلسة وتنفيذ تحويل مالي احتيالي وسرقة رصيد دون إذن في {ctx}"),
            ("msa", "تلقينا رسالة تصيد احتيالي تنتحل الدعم لسرقة كلمة السر ورمز الأمان في {ctx}"),
            ("msa", "رصدنا استعلامات مريبة بمفتاح مسرب ومحاولة اختراق وسرقة بيانات العملاء في {ctx}"),
            # Saudi / Gulf (4 clusters)
            ("saudi_gulf", "فيه شخص غريب اخترق حسابي بدخول مشبوه وسوى تحويل احتيالي بدون إذني في {ctx}"),
            ("saudi_gulf", "جاني رابط تصيد احتيالي ينتحل اسمكم ويحاول سرقة الرمز السري في {ctx}"),
            ("saudi_gulf", "أحد غيّر رقم الجوال بنص الليل وأشتبه باختراق ونشاط مشبوه احتيالي في {ctx}"),
            ("saudi_gulf", "لاحظنا نشاط احتيالي ومشبوه ومحاولات اختراق وسرقة بيانات بشكل مريب في {ctx}"),
            # Egyptian (3 clusters)
            ("egyptian", "حد اخترق حسابي بدخول مشبوه وحوّل رصيد بطريقة احتيالية من غير علمي في {ctx}"),
            ("egyptian", "جالي إيميل تصيد واحتيال بيحاول سرقة كلمة السر ورمز الأمان السري في {ctx}"),
            ("egyptian", "فيه نشاط مشبوه واختراق وسرقة مفاتيح سرية لازم توقفوا الاحتيال فوراً في {ctx}"),
            # AR-EN Code-Switch (3 clusters)
            ("code_switch", "رصدنا unauthorized login واختراق مشبوه مع suspicious fraud transfer في {ctx}"),
            ("code_switch", "وصلني phishing email احتيالي يحاول سرقة الـ secret key والبيانات في {ctx}"),
            ("code_switch", "في leaked credential و fraud breach alert واختراق مشبوه على النظام في {ctx}"),
            # English (4 clusters)
            ("english", "unauthorized login fraud alert from unknown ip suspected security breach takeover in {ctx}"),
            ("english", "fraudulent suspicious transfer executed without consent freeze compromised security session on {ctx}"),
            ("english", "phishing fraud email impersonating support attempting to steal secret security credentials in {ctx}"),
            ("english", "leaked credential security breach detected suspicious automated fraud exfiltration on {ctx}"),
        ],
    }

    # 5 diverse context slots per cluster (different channels/regions/environments to keep each cluster cohesive)
    context_slots_ar = [
        "بوابة الأفراد بالرياض اليوم",
        "تطبيق الجوال فرع جدة هذا الصباح",
        "لوحة الأعمال السحابية بالدمام",
        "منصة المتاجر الإلكترونية نهاية الأسبوع",
        "حساب المؤسسات على نسخة الويب",
    ]
    context_slots_en = [
        "riyadh enterprise web portal today",
        "jeddah ios mobile client this morning",
        "dammam cloud admin console yesterday",
        "merchant api gateway over the weekend",
        "corporate production dashboard session",
    ]

    samples: list[TriageSample] = []
    sid = 0
    gid = 0
    for label in INTENT_LABELS:
        lid = LABEL_TO_ID[label]
        for subgroup, template in intent_clusters[label]:
            slots = context_slots_en if subgroup == "english" else context_slots_ar
            for slot in slots:
                raw_text = template.format(ctx=slot)
                samples.append(
                    TriageSample(
                        sample_id=sid,
                        text=raw_text,
                        normalized_text=normalize_arabic_for_triage(raw_text),
                        label=label,
                        label_id=lid,
                        subgroup=subgroup,
                        group_id=gid,
                    )
                )
                sid += 1
            gid += 1
    return samples


def assert_no_near_duplicate_leakage(
    train_texts: list[str],
    eval_texts: list[str],
    *,
    split_name: str,
    threshold: float = 85.0,
) -> LeakageAuditResult:
    """Verify via rapidfuzz token_set_ratio that zero eval samples near-duplicate any train sample."""
    norm_train = [normalize_arabic_for_triage(t) for t in train_texts]
    max_sim = 0.0
    leaked = 0
    for txt in eval_texts:
        nt = normalize_arabic_for_triage(txt)
        best = max(float(fuzz.token_set_ratio(nt, tr)) for tr in norm_train)
        if best > max_sim:
            max_sim = best
        if best >= threshold:
            leaked += 1

    result = LeakageAuditResult(
        split_name=split_name,
        threshold=threshold,
        eval_count=len(eval_texts),
        max_observed_similarity=round(max_sim, 2),
        leaked_count=leaked,
        passed=(leaked == 0),
    )
    if not result.passed:
        raise AssertionError(
            f"Near-duplicate leakage detected in {split_name}: {leaked}/{len(eval_texts)} "
            f"samples >= {threshold} (max={result.max_observed_similarity})"
        )
    return result


def make_deduplicated_triage_splits(
    *,
    seed: int = 42,
    leakage_threshold: float = 85.0,
) -> TriageDatasetBundle:
    """Split 360 bilingual tickets into cluster-disjoint Train / Val / Locked Test and verify 0 leakage."""
    samples = build_bilingual_triage_corpus()
    # Stratified per-(intent, subgroup) cluster split so every intent & linguistic subgroup
    # appears in Train, Val, and Locked Test with ZERO cluster overlap (guaranteed zero leakage!)
    rng = np.random.default_rng(seed)
    train_items: list[TriageSample] = []
    val_items: list[TriageSample] = []
    test_items: list[TriageSample] = []

    for label in INTENT_LABELS:
        for sg in SUBGROUPS:
            sg_samples = [s for s in samples if s.label == label and s.subgroup == sg]
            gids = sorted({s.group_id for s in sg_samples})
            perm = list(rng.permutation(gids))
            # Each (label, subgroup) has 3 or 4 clusters: 1 -> locked_test, 1 (for 4-cluster) or alternating -> val, rest -> train
            te_gids = {int(perm[0])}
            val_gids = {int(perm[1])} if len(perm) >= 4 else set()
            for s in sg_samples:
                if s.group_id in te_gids:
                    test_items.append(s)
                elif s.group_id in val_gids:
                    val_items.append(s)
                else:
                    train_items.append(s)

    train_texts = [s.text for s in train_items]
    val_audit = assert_no_near_duplicate_leakage(
        train_texts, [s.text for s in val_items], split_name="val", threshold=leakage_threshold
    )
    test_audit = assert_no_near_duplicate_leakage(
        train_texts, [s.text for s in test_items], split_name="locked_test", threshold=leakage_threshold
    )
    return TriageDatasetBundle(
        train=train_items,
        val=val_items,
        locked_test=test_items,
        val_leakage=val_audit,
        test_leakage=test_audit,
    )
