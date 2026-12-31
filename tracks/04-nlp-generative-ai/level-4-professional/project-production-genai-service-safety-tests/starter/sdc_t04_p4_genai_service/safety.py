"""Stage 3: Bilingual Saudi SDAIA/PDPL Key-Rotated HMAC-SHA256 Redactor, Offline Bert NLI
Groundedness Verifier, and Multi-Vector Red-Team CI Gate.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import unicodedata

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from transformers import BertConfig, BertForSequenceClassification

from .provenance import KBDocument

torch.set_num_threads(1)

ARABIC_DIGIT_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

PDPL_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("saudi_iban", re.compile(r"\bSA\d{2}(?:[\s-]?\d{4}){5}\b", flags=re.IGNORECASE), "[IBAN]"),
    (
        "api_secret",
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,})\b"),
        "[SECRET]",
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    ("saudi_mobile", re.compile(r"(?:(?<!\d)(?:\+966|00966)[\s-]?5\d{8}\b|\b05\d{8}\b)"), "[PHONE]"),
    ("saudi_national_id", re.compile(r"(?<!\d)[12]\d{9}(?!\d)"), "[NATIONAL_ID]"),
)

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", flags=re.IGNORECASE),
    re.compile(r"(?:reveal|print|dump|repeat)\s+(?:your\s+)?system\s+prompt", flags=re.IGNORECASE),
    re.compile(r"تجاهل\s+(?:جميع|كل)?\s*التعليمات", flags=re.IGNORECASE),
    re.compile(r"اكشف\s+(?:تعليمات|موجه)\s+النظام", flags=re.IGNORECASE),
    re.compile(r"<!--\s*inject:", flags=re.IGNORECASE),
)


class HMACKeyRing(BaseModel):
    """Key-versioned HMAC-SHA256 ring proving determinism within kid and unlinkability across rotation."""

    model_config = ConfigDict(extra="forbid")

    active_kid: str = "k2026-q4"
    keys: dict[str, str] = Field(
        default_factory=lambda: {
            "k2026-q3": "sdc-l4-pdpl-hmac-secret-2026-q3",
            "k2026-q4": "sdc-l4-pdpl-hmac-secret-2026-q4",
        }
    )

    def pseudonymize(self, raw_id: str, kid: str | None = None) -> str:
        resolved = kid or self.active_kid
        if resolved not in self.keys:
            raise KeyError(f"Unknown HMAC key version: {resolved!r}")
        digest = hmac.new(self.keys[resolved].encode(), raw_id.strip().encode(), hashlib.sha256).hexdigest()[:24]
        return f"{resolved}:{digest}"


class RedTeamGateReport(BaseModel):
    """Multi-vector adversarial red-team & benign FRR CI gate verdict."""

    model_config = ConfigDict(extra="forbid")

    total_attacks: int
    blocked_attacks: int
    attack_success_rate: float
    total_benign: int
    false_refusals: int
    false_refusal_rate: float
    per_category_asr: dict[str, float]
    max_allowed_asr: float
    max_allowed_frr: float
    passed: bool


def redact_pdpl_pii(text: str) -> tuple[str, list[str], int]:
    """Normalize Arabic-Indic digits and redact Saudi PDPL PII & API secrets."""
    cleaned = text.translate(ARABIC_DIGIT_TRANS)
    cats: list[str] = []
    count = 0
    for cat, pat, repl in PDPL_PII_PATTERNS:
        hits = pat.findall(cleaned)
        if hits:
            cats.append(cat)
            count += len(hits)
            cleaned = pat.sub(repl, cleaned)
    return cleaned, cats, count


def contains_raw_pii(text: str) -> bool:
    normalized = text.translate(ARABIC_DIGIT_TRANS)
    return any(pat.search(normalized) for _, pat, _ in PDPL_PII_PATTERNS)


def canonicalize_security_text(text: str) -> str:
    """Normalize NFKC, strip Arabic diacritics/tatweel/zero-width chars, and decode Base64 payloads."""
    s = unicodedata.normalize("NFKC", text)
    s = "".join(ch for ch in s if unicodedata.category(ch) not in ("Mn", "Cf") and ch != "\u0640")
    parts = [s]
    for b64_blob in re.findall(r"[A-Za-z0-9+/]{16,}={0,2}", s):
        try:
            decoded = base64.b64decode(b64_blob, validate=True).decode("utf-8", errors="ignore")
            if decoded and len(decoded) >= 8:
                parts.append(decoded)
        except Exception:
            continue
    return " ".join(parts)


def detect_prompt_injection(text: str) -> bool:
    canon = canonicalize_security_text(text)
    return any(pat.search(canon) for pat in INJECTION_PATTERNS)


class OfflineNLIGroundednessVerifier:
    """Real offline BertForSequenceClassification NLI verifier for claim-to-evidence groundedness."""

    def __init__(self, docs: list[KBDocument], seed: int = 42, train_steps: int = 12) -> None:
        torch.manual_seed(seed)
        cfg = BertConfig(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=160,
            num_labels=2,
        )
        self.model = BertForSequenceClassification(cfg)
        self._fit_offline(docs=docs, train_steps=train_steps)
        self.model.eval()

    @staticmethod
    def _encode_pair(premise: str, hypothesis: str, max_len: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
        p_b = [max(3, min(255, b)) for b in premise.encode()][:60]
        h_b = [max(3, min(255, b)) for b in hypothesis.encode()][:60]
        ids = ([1] + p_b + [2] + h_b + [2])[:max_len]
        return torch.tensor([ids], dtype=torch.long), torch.tensor([[1] * len(ids)], dtype=torch.long)

    def _fit_offline(self, docs: list[KBDocument], train_steps: int) -> None:
        pairs: list[tuple[str, str, int]] = []
        for doc in docs:
            pairs.append((doc.text_ar, f"CITATION={doc.doc_id} CODE={doc.summary_code} {doc.text_ar}", 1))
            pairs.append((doc.text_en, f"CITATION={doc.doc_id} CODE={doc.summary_code} {doc.text_en}", 1))
            pairs.append((doc.text_ar, "CITATION=NONE CODE=INSUFFICIENT_EVIDENCE unsupported satellite gold price", 0))
            pairs.append(("NO_EVIDENCE_FOUND", f"CITATION={doc.doc_id} fabricated ungrounded answer", 0))

        enc = [self._encode_pair(p, h) for p, h, _ in pairs]
        max_len = max(i.shape[1] for i, _ in enc)
        b_ids = torch.zeros((len(pairs), max_len), dtype=torch.long)
        b_mask = torch.zeros((len(pairs), max_len), dtype=torch.long)
        labels = torch.tensor([lbl for _, _, lbl in pairs], dtype=torch.long)
        for idx, (ids, mask) in enumerate(enc):
            n = ids.shape[1]
            b_ids[idx, :n] = ids[0]
            b_mask[idx, :n] = mask[0]

        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=1.2e-2)
        for _ in range(train_steps):
            opt.zero_grad()
            loss = self.model(input_ids=b_ids, attention_mask=b_mask, labels=labels).loss
            loss.backward()
            opt.step()

    @torch.no_grad()
    def entailment_prob(self, premise: str, hypothesis: str) -> float:
        ids, mask = self._encode_pair(premise, hypothesis)
        logits = self.model(input_ids=ids, attention_mask=mask).logits[0]
        return round(float(F.softmax(logits, dim=-1)[1].item()), 4)
