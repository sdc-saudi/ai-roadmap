"""Arabic/bilingual orthographic normalizer + Dual-Mode Dense Embeddings (Live OpenAI HTTPX vs Offline Fixture)."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Sequence
from typing import Protocol

import httpx
import numpy as np

ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u0621-\u064A0-9]+")

BILINGUAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "ما",
        "وما",
        "من",
        "الي",
        "في",
        "علي",
        "عن",
        "مع",
        "او",
        "هذا",
        "هذه",
        "هو",
        "هي",
        "هل",
        "كيف",
        "متي",
        "اين",
        "له",
        "لها",
        "فيها",
        "التي",
        "الذي",
        "ان",
        "كل",
        "بعد",
        "قبل",
        "دون",
        "عند",
        "فقط",
        "وفق",
        "كم",
        "سنه",
        "the",
        "is",
        "are",
        "was",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "a",
        "an",
        "what",
        "do",
        "does",
        "how",
        "when",
        "where",
        "mean",
        "target",
        "default",
        "during",
        "tenant",
        "tenants",
        "مستاجر",
    }
)


def resolve_api_key(secret_name: str = "OPENAI_API_KEY") -> str | None:
    """Resolve API credentials from Google Colab Secrets (`userdata`) first, then environment variables."""
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        val = userdata.get(secret_name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(secret_name)
    return env_val.strip() if env_val else None


def normalize_bilingual(text: str) -> str:
    """Normalize Arabic alef/yaa/taa-marbuta, remove tashkeel/tatweel, convert Eastern digits, and lowercase Latin."""
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = ARABIC_DIACRITICS_RE.sub("", norm)
    norm = norm.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"}))
    norm = norm.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    return re.sub(r"\s+", " ", norm).strip()


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize normalized bilingual text preserving hyphenated policy/error IDs while removing stopwords."""
    return [tok for tok in TOKEN_RE.findall(normalize_bilingual(text)) if tok not in BILINGUAL_STOPWORDS]


class EmbeddingProvider(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class DeterministicPolicyFixtureEmbedder:
    """EXPLICIT OFFLINE FIXTURE ONLY — 32-dim orthogonal semantic-axis embedder for deterministic CI/pytest.

    Axes 0..23 represent the 24 enterprise policy topics across public, Riyadh, Jeddah, and finance_internal
    tenants. Axis 31 is reserved strictly for unmatched out-of-domain queries so cos(corpus_chunk, OOD) == 0.0.
    """

    dim = 32
    _OOD_AXIS = 31

    # Each domain maps bilingual Arabic synonyms + English phrases to a dedicated orthogonal axis
    _AXIS_KEYWORDS: dict[int, tuple[str, ...]] = {
        0: ("uv.lock", "بايثون", "اعتماديات", "عزل"),
        1: ("تدوير", "مفاتيح", "api", "خمول"),
        2: ("تجمد", "اجمد", "تجميد", "ايقاف", "تعليق", "الاشتراك", "الرسوم", "فوتره", "ملفاتي"),
        3: ("استرداد", "البطاقه", "البنكيه", "المبلغ", "الغاء الطلب"),
        4: ("توافر", "p1", "99.95", "حوادث الاولويه"),
        5: ("pdpl", "aes-256", "sa-central-1", "الخصوصيه", "حمايه البيانات", "سجلات المحادثات"),
        6: ("err-409", "err-429", "idempotency", "throttling"),
        7: ("postgresql", "rpo", "snapshots", "backup", "restore"),
        8: ("prompt caching", "prefix", "gateway", "cached"),
        9: ("hnsw", "ef_construct", "hnsw_ef", "qdrant", "quantization"),
        10: ("mfa", "المصادقه الثنائيه", "الجلسات الاداريه"),
        11: ("الامتناع", "الاقتباس الحرفي", "rag", "استشهاد"),
        # Tenant Riyadh dedicated axes (12..15)
        12: ("الرياض", "99.99", "8 دقائق", "مناوبه مباشر"),
        13: ("riyadh", "hsm", "cmk", "customer-managed", "21 days"),
        14: ("مهله سداد 45", "500 مقعد", "خصم سنوي"),
        15: ("worm", "legal hold", "5 years"),
        # Tenant Jeddah dedicated axes (16..19)
        16: ("جده", "99.90", "20 دقيقه", "يوم السبت"),
        17: ("jeddah", "logistics", "burst", "port-clearance", "600 requests"),
        18: ("الحد الائتماني", "250000", "net-30", "الشحن الشهري"),
        19: ("warehouse", "cidr", "allowlists", "tls 1.3"),
        # Finance Internal dedicated axes (20..23)
        20: ("finance_auditor", "التدقيق المالي", "توقيع رقمي", "المراجعه الربعية", "المراجعه الربعيه", "7 سنوات"),
        21: ("treasury", "wire", "50000 sar", "dual-signatory"),
        22: ("سقف الانفاق", "18000", "ميزانيه نماذج"),
        23: ("ifrs-15", "revenue recognition", "quarter-end"),
    }

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            norm = normalize_bilingual(text)
            vec = np.zeros(self.dim, dtype=np.float32)
            matched = False
            for axis, keywords in self._AXIS_KEYWORDS.items():
                score = sum(1.0 for kw in keywords if kw in norm)
                if score > 0.0:
                    vec[axis] = score
                    matched = True
            if not matched:
                vec[self._OOD_AXIS] = 1.0
            nrm = float(np.linalg.norm(vec))
            unit = vec / nrm if nrm > 1e-12 else vec
            vectors.append([round(float(x), 6) for x in unit])
        return vectors


class OpenAIEmbeddingAdapter:
    """Live HTTPX embedding adapter calling `/v1/embeddings` when `MODE=LIVE_API` is explicitly enabled."""

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dim: int = 256,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        resolved = api_key or resolve_api_key("OPENAI_API_KEY")
        if not resolved:
            raise RuntimeError("OPENAI_API_KEY is required for live OpenAIEmbeddingAdapter.")
        self.model = model
        self.dim = dim
        self._api_key = resolved
        self._base_url = base_url.rstrip("/")

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self._base_url}/embeddings",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self.model, "input": list(texts), "dimensions": self.dim},
            )
        resp.raise_for_status()
        items = sorted(resp.json()["data"], key=lambda row: int(row["index"]))
        out: list[list[float]] = []
        for item in items:
            arr = np.asarray(item["embedding"], dtype=np.float32)
            nrm = float(np.linalg.norm(arr))
            unit = arr / nrm if nrm > 1e-12 else arr
            out.append([round(float(x), 6) for x in unit])
        return out
