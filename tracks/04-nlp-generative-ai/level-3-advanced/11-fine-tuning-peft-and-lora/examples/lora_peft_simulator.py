#!/usr/bin/env python3
"""Station 11 Lab: Bilingual Corpus Curation (MinHash LSH + 13-gram Decontamination),
Real PEFT LoRA on Qwen2ForCausalLM, Assistant-Only -100 Masking, 4D Block-Diagonal
Sequence Packing, QLoRA 7B VRAM Accounting & SafeTensors Adapter Reload Parity.

Runs 100% offline on CPU in < 2.5s (and transparently uses CUDA when available).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, TaskType, get_peft_model  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

torch.set_num_threads(1)

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
HTML_BOILERPLATE_RE = re.compile(r"<[^>]+>|cookie\s+policy|subscribe\s+now|جميع\s+الحقوق\s+محفوظة", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_WORD_RE = re.compile(r"[\u0600-\u06FF]+|[A-Za-z0-9_]+")


# ---------------------------------------------------------------------------
# Pydantic v2 Contracts
# ---------------------------------------------------------------------------


class PeftLoraLabConfig(BaseModel):
    """Deterministic configuration for Station 11 offline PEFT/LoRA engineering lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    vocab_size: int = 256
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 1
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    max_position_embeddings: int = 128
    lora_rank: int = 8
    lora_alpha: int = 16
    train_steps: int = 12
    learning_rate: float = 0.045
    minhash_bands: int = 8
    minhash_rows: int = 4
    decontam_ngram: int = 13
    decontam_fuzzy_threshold: float = 82.0


class CorpusCurationReport(BaseModel):
    """Audit metrics for bilingual corpus quality filtering, MinHash LSH dedup & decontamination."""

    model_config = ConfigDict(extra="forbid")

    raw_doc_count: int
    after_quality_filter: int
    after_lsh_dedup: int
    after_decontamination: int
    rejected_quality_ids: list[str]
    lsh_duplicate_pairs: list[tuple[str, str]]
    contaminated_doc_ids: list[str]
    lsh_collision_prob_j08: float
    lsh_collision_prob_j02: float


class VramBudgetItem(BaseModel):
    """Analytical GPU VRAM breakdown (GB) for 7B LLM fine-tuning regimes."""

    model_config = ConfigDict(extra="forbid")

    method: str
    weights_gb: float
    gradients_gb: float
    optimizer_states_gb: float
    activations_gb: float
    total_gb: float
    fits_colab_t4_16gb: bool


class PackingIsolationAudit(BaseModel):
    """Numerical proof that 4D block-diagonal causal masking eliminates cross-document bleed."""

    model_config = ConfigDict(extra="forbid")

    naive_cross_doc_max_diff: float
    isolated_4d_cross_doc_max_diff: float
    doc1_len: int
    doc2_len: int
    packed_seq_len: int


class LoraTrainingReport(BaseModel):
    """Full Station 11 Proof-of-Build report."""

    model_config = ConfigDict(extra="forbid")

    device: str
    curation: CorpusCurationReport
    total_params: int
    trainable_params: int
    trainable_ratio_pct: float
    prompt_tokens_masked: int
    assistant_tokens_supervised: int
    initial_loss: float
    final_loss: float
    base_weights_max_drift: float
    safetensors_reload_max_diff: float
    safetensors_sha256: str
    merge_unload_max_diff: float
    packing_audit: PackingIsolationAudit
    vram_7b_budgets: list[VramBudgetItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Pillar 1: Bilingual Corpus Filtering, MinHash LSH & Benchmark Decontamination
# ---------------------------------------------------------------------------


def build_bilingual_sft_corpus() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return a realistic bilingual Arabic/English training corpus with deliberate hazards
    plus held-out ArabicMMLU-style evaluation probes for decontamination testing."""
    raw_docs = [
        {
            "id": "ar_clean_1",
            "lang": "ar",
            "prompt": "اشرح بإيجاز متى نستخدم LoRA بدلاً من RAG في الأنظمة الإنتاجية.",
            "response": "يُستخدم LoRA لضبط الأسلوب والمصطلحات واللهجة العربية داخل أوزان النموذج، بينما يُستخدم RAG للحقائق المتغيرة يومياً مع توثيق المصدر.",
        },
        {
            "id": "ar_clean_2",
            "lang": "ar",
            "prompt": "ما فائدة حجب رموز السؤال بالقيمة -100 أثناء التدريب الموجّه SFT؟",
            "response": "حجب رموز السؤال بالقيمة -100 يمنع دالة الخسارة من حساب التدرجات على تعليمات المستخدم، فيتركز التعلّم على جودة رد المساعد فقط.",
        },
        {
            "id": "en_clean_1",
            "lang": "en",
            "prompt": "Why does QLoRA use 4-bit NormalFloat (NF4) quantization for frozen weights?",
            "response": "NF4 is information-theoretically optimal for normally distributed pretrained weights, cutting 7B weight memory from 14 GB to under 4 GB.",
        },
        {
            "id": "ar_near_dup_1",
            "lang": "ar",
            "prompt": "اشرح باختصار متى نستخدم LoRA بدلا من RAG في الانظمة الانتاجية.",
            "response": "يُستخدم LoRA لضبط الأسلوب والمصطلحات واللهجة العربية داخل أوزان النموذج، بينما يُستخدم RAG للحقائق المتغيرة يومياً مع توثيق المصدر.",
        },
        {
            "id": "en_near_dup_1",
            "lang": "en",
            "prompt": "Why does QLoRA use 4-bit NormalFloat (NF4) quantization for frozen base weights?",
            "response": "NF4 is information-theoretically optimal for normally distributed pretrained weights, cutting 7B weight memory from 14 GB to under 4 GB.",
        },
        {
            "id": "junk_html_boilerplate",
            "lang": "en",
            "prompt": "<div>Cookie Policy</div> Subscribe now!!!",
            "response": "<span>جميع الحقوق محفوظة 2026</span> <div>click here</div>",
        },
        {
            "id": "junk_repetition_loop",
            "lang": "ar",
            "prompt": "لخّص سياسة التحديث",
            "response": "التحديث مهم جداً التحديث مهم جداً التحديث مهم جداً التحديث مهم جداً التحديث مهم جداً التحديث مهم جداً",
        },
        {
            "id": "contaminated_arabicmmlu_exact",
            "lang": "ar",
            "prompt": "ما هي المدينة السعودية التي تقع فيها جامعة الملك عبدالله للعلوم والتقنية وتعد مركزاً للأبحاث المتقدمة على ساحل البحر الأحمر؟",
            "response": "تقع جامعة الملك عبدالله للعلوم والتقنية في مدينة ثول شمال جدة على ساحل البحر الأحمر.",
        },
        {
            "id": "contaminated_arabicmmlu_fuzzy",
            "lang": "en",
            "prompt": "Which layer normalization variant removes mean-centering and scales activations only by root mean square in Llama and Qwen2 architectures?",
            "response": "RMSNorm removes mean subtraction and normalizes activations by their root mean square, reducing overhead.",
        },
        {
            "id": "ar_clean_3",
            "lang": "ar",
            "prompt": "كيف يمنع القناع رباعي الأبعاد تسرب الانتباه عند تكديس المستندات؟",
            "response": "يضع القناع رباعي الأبعاد قيمة سالبة لانهائية بين رموز أي مستندين مختلفين في نفس الحزمة، فيرى كل مستند رموزه السابقة فقط.",
        },
    ]

    heldout_probes = [
        {
            "probe_id": "ArabicMMLU_SA_Geo_01",
            "text": "ما هي المدينة السعودية التي تقع فيها جامعة الملك عبدالله للعلوم والتقنية وتعد مركزاً للأبحاث المتقدمة على ساحل البحر الأحمر؟ الإجابة الصحيحة: ثول.",
        },
        {
            "probe_id": "LLM_Arch_Bench_02",
            "text": "Which layer normalization variant removes mean-centering and scales activations only by root mean square in Llama and Qwen2 models?",
        },
    ]
    return raw_docs, heldout_probes


def _word_repeat_ratio(text: str, n: int = 3) -> float:
    words = TOKEN_WORD_RE.findall(text.lower())
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def filter_bilingual_corpus(docs: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    """Filter boilerplate HTML, low alphabetic script ratio, and repetition degeneration."""
    kept: list[dict[str, str]] = []
    rejected: list[str] = []
    for doc in docs:
        combined = f"{doc['prompt']} {doc['response']}".strip()
        if HTML_BOILERPLATE_RE.search(combined):
            rejected.append(doc["id"])
            continue
        cleaned = WHITESPACE_RE.sub(" ", combined)
        non_space = [ch for ch in cleaned if not ch.isspace()]
        if len(non_space) < 40:
            rejected.append(doc["id"])
            continue
        alpha_count = len(ARABIC_CHAR_RE.findall(cleaned)) + len(LATIN_CHAR_RE.findall(cleaned))
        if (alpha_count / len(non_space)) < 0.55:
            rejected.append(doc["id"])
            continue
        if _word_repeat_ratio(doc["response"], n=3) > 0.35:
            rejected.append(doc["id"])
            continue
        kept.append(doc)
    return kept, rejected


def lsh_collision_probability(jaccard: float, bands: int, rows: int) -> float:
    """Analytical LSH candidate-pair collision probability: P = 1 - (1 - J^r)^b."""
    return 1.0 - (1.0 - (jaccard**rows)) ** bands


def _char_shingles(text: str, k: int = 5) -> set[str]:
    norm = WHITESPACE_RE.sub(" ", text.lower().strip())
    if len(norm) <= k:
        return {norm}
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def _minhash_signature(shingles: set[str], num_hashes: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    prime = (1 << 61) - 1
    a = rng.integers(1, prime - 1, size=num_hashes, dtype=np.uint64)
    b = rng.integers(0, prime - 1, size=num_hashes, dtype=np.uint64)
    sig = np.full(num_hashes, np.uint64(prime), dtype=np.uint64)
    for sh in shingles:
        h = int.from_bytes(hashlib.blake2b(sh.encode("utf-8"), digest_size=8).digest(), "little") % prime
        vals = (a * np.uint64(h) + b) % np.uint64(prime)
        sig = np.minimum(sig, vals)
    return sig


def minhash_lsh_deduplicate(
    docs: list[dict[str, str]],
    *,
    bands: int = 8,
    rows: int = 4,
    jaccard_verify_threshold: float = 0.65,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[tuple[str, str]]]:
    """Deduplicate bilingual documents via MinHash + LSH banding with exact Jaccard verification."""
    num_hashes = bands * rows
    shingle_map: dict[str, set[str]] = {}
    buckets: dict[tuple[int, bytes], list[int]] = {}
    candidate_pairs: set[tuple[int, int]] = set()

    for idx, doc in enumerate(docs):
        text = f"{doc['prompt']} {doc['response']}"
        shingles = _char_shingles(text, k=5)
        shingle_map[doc["id"]] = shingles
        sig = _minhash_signature(shingles, num_hashes=num_hashes, seed=seed)
        for band_idx in range(bands):
            band_slice = sig[band_idx * rows : (band_idx + 1) * rows].tobytes()
            key = (band_idx, band_slice)
            for prev_idx in buckets.get(key, []):
                candidate_pairs.add((min(prev_idx, idx), max(prev_idx, idx)))
            buckets.setdefault(key, []).append(idx)

    dropped_indices: set[int] = set()
    dup_pairs: list[tuple[str, str]] = []
    for i, j in sorted(candidate_pairs):
        if j in dropped_indices:
            continue
        si = shingle_map[docs[i]["id"]]
        sj = shingle_map[docs[j]["id"]]
        jaccard = len(si & sj) / max(1, len(si | sj))
        if jaccard >= jaccard_verify_threshold:
            dropped_indices.add(j)
            dup_pairs.append((docs[i]["id"], docs[j]["id"]))

    deduped = [doc for idx, doc in enumerate(docs) if idx not in dropped_indices]
    return deduped, dup_pairs


def decontaminate_against_probes(
    docs: list[dict[str, str]],
    probes: list[dict[str, str]],
    *,
    ngram_size: int = 13,
    fuzzy_threshold: float = 82.0,
) -> tuple[list[dict[str, str]], list[str]]:
    """Remove training examples leaking held-out benchmarks via 13-gram & rapidfuzz matching."""
    probe_ngrams: set[tuple[str, ...]] = set()
    probe_texts: list[str] = []
    for pr in probes:
        words = TOKEN_WORD_RE.findall(pr["text"].lower())
        probe_texts.append(" ".join(words))
        if len(words) >= ngram_size:
            for i in range(len(words) - ngram_size + 1):
                probe_ngrams.add(tuple(words[i : i + ngram_size]))

    clean_docs: list[dict[str, str]] = []
    contaminated_ids: list[str] = []
    for doc in docs:
        doc_words = TOKEN_WORD_RE.findall(f"{doc['prompt']} {doc['response']}".lower())
        doc_str = " ".join(doc_words)
        exact_hit = False
        if len(doc_words) >= ngram_size:
            for i in range(len(doc_words) - ngram_size + 1):
                if tuple(doc_words[i : i + ngram_size]) in probe_ngrams:
                    exact_hit = True
                    break
        fuzzy_hit = any(fuzz.token_set_ratio(doc_str, pt) >= fuzzy_threshold for pt in probe_texts)
        if exact_hit or fuzzy_hit:
            contaminated_ids.append(doc["id"])
        else:
            clean_docs.append(doc)
    return clean_docs, contaminated_ids


# ---------------------------------------------------------------------------
# Pillar 2: Analytical 7B VRAM Budget (Full FT vs LoRA FP16 vs QLoRA NF4)
# ---------------------------------------------------------------------------


def compute_7b_vram_budgets(
    params_billions: float = 7.6,
    lora_trainable_fraction: float = 0.015,
    activations_gb: float = 3.2,
) -> list[VramBudgetItem]:
    """Compare analytical GPU memory footprints (GB) for 7.6B LLM (e.g. Qwen2.5-7B / ALLaM-7B)."""
    bytes_per_gb = 1024**3
    n_params = params_billions * 1e9
    n_lora = n_params * lora_trainable_fraction

    # 1. Full Fine-Tuning (BF16 weights + FP32 master/AdamW m,v = 12B/param + BF16 grads)
    full_w = (n_params * 2.0) / bytes_per_gb
    full_g = (n_params * 2.0) / bytes_per_gb
    full_opt = (n_params * 12.0) / bytes_per_gb  # FP32 master(4) + m(4) + v(4)
    full_tot = full_w + full_g + full_opt + activations_gb

    # 2. LoRA FP16/BF16 (frozen BF16 base + trainable adapters with FP32 AdamW)
    lora_w = (n_params * 2.0 + n_lora * 2.0) / bytes_per_gb
    lora_g = (n_lora * 2.0) / bytes_per_gb
    lora_opt = (n_lora * 12.0) / bytes_per_gb
    lora_tot = lora_w + lora_g + lora_opt + activations_gb

    # 3. QLoRA 4-bit NF4 + double quantization (~4.127 bits/param = 0.516 bytes/param) + paged AdamW
    qlora_w = (n_params * 0.516 + n_lora * 2.0) / bytes_per_gb
    qlora_g = (n_lora * 2.0) / bytes_per_gb
    qlora_opt = (n_lora * 8.0) / bytes_per_gb  # 8-bit paged AdamW for adapters
    qlora_act = activations_gb * 0.75  # gradient checkpointing
    qlora_tot = qlora_w + qlora_g + qlora_opt + qlora_act

    items = [
        VramBudgetItem(
            method="Full FT (BF16 + AdamW)",
            weights_gb=round(full_w, 2),
            gradients_gb=round(full_g, 2),
            optimizer_states_gb=round(full_opt, 2),
            activations_gb=round(activations_gb, 2),
            total_gb=round(full_tot, 2),
            fits_colab_t4_16gb=full_tot <= 15.0,
        ),
        VramBudgetItem(
            method="LoRA (BF16 Base, r=16)",
            weights_gb=round(lora_w, 2),
            gradients_gb=round(lora_g, 2),
            optimizer_states_gb=round(lora_opt, 2),
            activations_gb=round(activations_gb, 2),
            total_gb=round(lora_tot, 2),
            fits_colab_t4_16gb=lora_tot <= 15.0,
        ),
        VramBudgetItem(
            method="QLoRA (4-bit NF4 + DQ, r=16)",
            weights_gb=round(qlora_w, 2),
            gradients_gb=round(qlora_g, 2),
            optimizer_states_gb=round(qlora_opt, 2),
            activations_gb=round(qlora_act, 2),
            total_gb=round(qlora_tot, 2),
            fits_colab_t4_16gb=qlora_tot <= 15.0,
        ),
    ]
    return items


# ---------------------------------------------------------------------------
# Pillar 3: Compact Offline Qwen2ForCausalLM + PEFT LoRA + Masking + Packing
# ---------------------------------------------------------------------------


def encode_sft_example_with_assistant_mask(
    prompt: str,
    response: str,
    *,
    vocab_size: int = 256,
    max_len: int = 64,
) -> tuple[list[int], list[int]]:
    """Byte-level UTF-8 encoding with exact assistant-only -100 label masking.

    Special reserved IDs: 0=PAD, 1=BOS, 2=SEP(assistant boundary), 3=EOS;
    UTF-8 bytes are mapped deterministically into [4, vocab_size - 1].
    """
    usable = vocab_size - 4
    prompt_ids = [1] + [4 + (b % usable) for b in prompt.encode("utf-8")[: (max_len // 2) - 2]] + [2]
    resp_budget = max(4, max_len - len(prompt_ids) - 1)
    resp_ids = [4 + (b % usable) for b in response.encode("utf-8")[:resp_budget]] + [3]

    input_ids = prompt_ids + resp_ids
    # Prompt tokens MUST be masked with -100 so loss only supervises assistant generation
    labels = [-100] * len(prompt_ids) + resp_ids
    return input_ids, labels


def build_block_diagonal_causal_mask(
    doc_ids: list[int],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build a 4D additive causal attention mask (1, 1, L, L) isolating packed documents.

    Entry [0, 0, q, k] is 0.0 iff k <= q AND doc_ids[q] == doc_ids[k]; else -1e9.
    """
    seq_len = len(doc_ids)
    doc_tensor = torch.tensor(doc_ids, dtype=torch.long, device=device)
    same_doc = doc_tensor.unsqueeze(1) == doc_tensor.unsqueeze(0)
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    allowed = same_doc & causal
    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
    mask = mask.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), -1e9)
    return mask


def audit_4d_packing_isolation(
    model: torch.nn.Module,
    doc1_ids: list[int],
    doc2_ids: list[int],
    device: torch.device,
) -> PackingIsolationAudit:
    """Prove mathematically that naive packing bleeds across documents while 4D block-diagonal
    masking achieves zero cross-document attention bleed (< 1e-6)."""
    model.eval()
    doc1_mutated = [(tok + 17) % 240 + 4 for tok in doc1_ids]
    packed_a = torch.tensor([doc1_ids + doc2_ids], dtype=torch.long, device=device)
    packed_b = torch.tensor([doc1_mutated + doc2_ids], dtype=torch.long, device=device)

    doc_segments = [0] * len(doc1_ids) + [1] * len(doc2_ids)
    # Independent per-document position_ids (reset to 0 at doc2 start)
    pos_ids = torch.tensor([list(range(len(doc1_ids))) + list(range(len(doc2_ids)))], dtype=torch.long, device=device)
    mask_4d = build_block_diagonal_causal_mask(doc_segments, dtype=torch.float32, device=device)

    with torch.no_grad():
        # 1. Naive packing (standard causal mask across the entire packed sequence)
        logits_naive_a = model(input_ids=packed_a).logits[:, len(doc1_ids) :, :]
        logits_naive_b = model(input_ids=packed_b).logits[:, len(doc1_ids) :, :]
        naive_diff = float((logits_naive_a - logits_naive_b).abs().max().item())

        # 2. Document-isolated 4D block-diagonal packing + reset position_ids
        logits_iso_a = model(input_ids=packed_a, attention_mask=mask_4d, position_ids=pos_ids).logits[
            :, len(doc1_ids) :, :
        ]
        logits_iso_b = model(input_ids=packed_b, attention_mask=mask_4d, position_ids=pos_ids).logits[
            :, len(doc1_ids) :, :
        ]
        iso_diff = float((logits_iso_a - logits_iso_b).abs().max().item())

    return PackingIsolationAudit(
        naive_cross_doc_max_diff=naive_diff,
        isolated_4d_cross_doc_max_diff=iso_diff,
        doc1_len=len(doc1_ids),
        doc2_len=len(doc2_ids),
        packed_seq_len=len(doc1_ids) + len(doc2_ids),
    )


def create_compact_qwen2_lora(cfg: PeftLoraLabConfig, device: torch.device) -> tuple[Any, Qwen2Config, LoraConfig]:
    """Instantiate an offline compact Qwen2ForCausalLM wrapped with real PEFT LoRA adapters."""
    torch.manual_seed(cfg.seed)
    qwen_cfg = Qwen2Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=cfg.max_position_embeddings,
        initializer_range=0.18,
        attn_implementation="eager",
    )
    base_model = Qwen2ForCausalLM(qwen_cfg).to(device)
    lora_cfg = LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(base_model, lora_cfg).to(device)
    return peft_model, qwen_cfg, lora_cfg


def run_peft_lora_lab(
    config: PeftLoraLabConfig | None = None,
) -> tuple[LoraTrainingReport, dict[str, Any]]:
    """Run the end-to-end Station 11 offline PEFT/LoRA engineering lab."""
    cfg = config or PeftLoraLabConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Bilingual corpus quality filter -> MinHash LSH dedup -> benchmark decontamination
    raw_docs, probes = build_bilingual_sft_corpus()
    filtered_docs, rejected_quality_ids = filter_bilingual_corpus(raw_docs)
    deduped_docs, lsh_dup_pairs = minhash_lsh_deduplicate(
        filtered_docs,
        bands=cfg.minhash_bands,
        rows=cfg.minhash_rows,
        seed=cfg.seed,
    )
    clean_docs, contaminated_ids = decontaminate_against_probes(
        deduped_docs,
        probes,
        ngram_size=cfg.decontam_ngram,
        fuzzy_threshold=cfg.decontam_fuzzy_threshold,
    )

    curation_report = CorpusCurationReport(
        raw_doc_count=len(raw_docs),
        after_quality_filter=len(filtered_docs),
        after_lsh_dedup=len(deduped_docs),
        after_decontamination=len(clean_docs),
        rejected_quality_ids=rejected_quality_ids,
        lsh_duplicate_pairs=lsh_dup_pairs,
        contaminated_doc_ids=contaminated_ids,
        lsh_collision_prob_j08=round(lsh_collision_probability(0.8, cfg.minhash_bands, cfg.minhash_rows), 4),
        lsh_collision_prob_j02=round(lsh_collision_probability(0.2, cfg.minhash_bands, cfg.minhash_rows), 4),
    )

    # 2. Build packed training batch with assistant-only -100 label masking
    encoded_pairs = [
        encode_sft_example_with_assistant_mask(d["prompt"], d["response"], vocab_size=cfg.vocab_size, max_len=40)
        for d in clean_docs
    ]
    packed_input_ids: list[int] = []
    packed_labels: list[int] = []
    packed_doc_ids: list[int] = []
    packed_pos_ids: list[int] = []
    for seg_idx, (inp, lbl) in enumerate(encoded_pairs):
        packed_input_ids.extend(inp)
        packed_labels.extend(lbl)
        packed_doc_ids.extend([seg_idx] * len(inp))
        packed_pos_ids.extend(range(len(inp)))

    prompt_tokens_masked = sum(1 for y in packed_labels if y == -100)
    assistant_tokens_supervised = sum(1 for y in packed_labels if y != -100)

    input_tensor = torch.tensor([packed_input_ids], dtype=torch.long, device=device)
    label_tensor = torch.tensor([packed_labels], dtype=torch.long, device=device)
    pos_tensor = torch.tensor([packed_pos_ids], dtype=torch.long, device=device)
    mask_4d = build_block_diagonal_causal_mask(packed_doc_ids, dtype=torch.float32, device=device)

    # 3. Create Qwen2ForCausalLM + PEFT LoRA and snapshot frozen base weights
    peft_model, qwen_cfg, lora_cfg = create_compact_qwen2_lora(cfg, device)
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())

    frozen_snapshot = {
        name: param.detach().clone()
        for name, param in peft_model.named_parameters()
        if not param.requires_grad
    }

    # Audit 4D block-diagonal cross-doc isolation BEFORE training
    packing_audit = audit_4d_packing_isolation(
        peft_model,
        encoded_pairs[0][0][:16],
        encoded_pairs[1][0][:16],
        device=device,
    )

    # 4. Real LoRA SFT optimization with assistant-only -100 loss & 4D isolated packing
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=0.0,
    )
    loss_history: list[float] = []
    peft_model.train()
    for _step in range(cfg.train_steps):
        optimizer.zero_grad(set_to_none=True)
        out = peft_model(
            input_ids=input_tensor,
            attention_mask=mask_4d,
            position_ids=pos_tensor,
        )
        # Causal shift with -100 ignore_index
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = label_tensor[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    # Verify frozen base weights did not move by a single bit
    base_drift = max(
        float((param.detach() - frozen_snapshot[name]).abs().max().item())
        for name, param in peft_model.named_parameters()
        if not param.requires_grad
    )

    # 5. SafeTensors adapter save/reload parity & SHA-256 checksum
    peft_model.eval()
    adapter_state = {
        k: v.detach().cpu().contiguous()
        for k, v in peft_model.state_dict().items()
        if "lora_" in k
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        st_path = Path(tmpdir) / "adapter_model.safetensors"
        save_file(adapter_state, str(st_path))
        st_sha256 = hashlib.sha256(st_path.read_bytes()).hexdigest()
        reloaded_adapter = load_file(str(st_path), device=str(device))

    # Clone base weights into fresh PEFT model and load SafeTensors adapter
    reloaded_base = Qwen2ForCausalLM(qwen_cfg).to(device)
    base_state_clean = {
        k.replace("base_model.model.", "").replace(".base_layer", ""): v.detach().clone()
        for k, v in peft_model.state_dict().items()
        if "lora_" not in k
    }
    reloaded_base.load_state_dict(base_state_clean, strict=True)
    reloaded_peft = get_peft_model(reloaded_base, lora_cfg).to(device)
    missing, unexpected = reloaded_peft.load_state_dict(reloaded_adapter, strict=False)
    assert not unexpected, f"Unexpected adapter keys: {unexpected}"
    assert all("lora_" not in k for k in missing)
    reloaded_peft.eval()

    with torch.no_grad():
        orig_logits = peft_model(input_ids=input_tensor, attention_mask=mask_4d, position_ids=pos_tensor).logits
        reloaded_logits = reloaded_peft(input_ids=input_tensor, attention_mask=mask_4d, position_ids=pos_tensor).logits
        st_reload_diff = float((orig_logits - reloaded_logits).abs().max().item())

        # 6. Merge-and-unload equivalence check: W_eff = W_0 + (alpha/r) * B @ A
        merged_model = copy.deepcopy(peft_model).merge_and_unload()
        merged_model.eval()
        merged_logits = merged_model(input_ids=input_tensor, attention_mask=mask_4d, position_ids=pos_tensor).logits
        merge_diff = float((orig_logits - merged_logits).abs().max().item())

    vram_budgets = compute_7b_vram_budgets()

    report = LoraTrainingReport(
        device=str(device),
        curation=curation_report,
        total_params=total_params,
        trainable_params=trainable_params,
        trainable_ratio_pct=round(100.0 * trainable_params / total_params, 2),
        prompt_tokens_masked=prompt_tokens_masked,
        assistant_tokens_supervised=assistant_tokens_supervised,
        initial_loss=round(loss_history[0], 4),
        final_loss=round(loss_history[-1], 4),
        base_weights_max_drift=base_drift,
        safetensors_reload_max_diff=st_reload_diff,
        safetensors_sha256=st_sha256,
        merge_unload_max_diff=merge_diff,
        packing_audit=packing_audit,
        vram_7b_budgets=vram_budgets,
    )

    artifacts = {
        "loss_history": loss_history,
        "lsh_bands": cfg.minhash_bands,
        "lsh_rows": cfg.minhash_rows,
        "clean_doc_ids": [d["id"] for d in clean_docs],
    }
    return report, artifacts


# ---------------------------------------------------------------------------
# 3-Panel Diagnostic Plot
# ---------------------------------------------------------------------------


def plot_peft_lora_diagnostics(
    report: LoraTrainingReport,
    artifacts: dict[str, Any],
    out_path: Path | None = None,
) -> plt.Figure:
    """Render 3-panel diagnostic figure: LSH S-curve, 7B VRAM budgets, and LoRA loss + packing audit."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: MinHash LSH S-Curve (b bands x r rows)
    ax0 = axes[0]
    j_vals = np.linspace(0.0, 1.0, 200)
    b = artifacts["lsh_bands"]
    r = artifacts["lsh_rows"]
    p_vals = [lsh_collision_probability(float(j), b, r) for j in j_vals]
    threshold = (1.0 / b) ** (1.0 / r)
    ax0.plot(j_vals, p_vals, color="#0B6E4F", linewidth=2.4, label=f"LSH (b={b}, r={r})")
    ax0.axvline(threshold, color="#D95D39", linestyle="--", linewidth=1.4, label=f"Inflection J≈{threshold:.2f}")
    ax0.set_title("MinHash LSH Collision Probability", fontsize=11, fontweight="bold")
    ax0.set_xlabel("Jaccard Similarity (J)")
    ax0.set_ylabel("P(Candidate Pair)")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8.5)

    # Panel 2: 7.6B LLM VRAM Budget Breakdown (GB)
    ax1 = axes[1]
    labels = ["Full FT\n(BF16)", "LoRA\n(BF16)", "QLoRA\n(4-bit NF4)"]
    weights = [x.weights_gb for x in report.vram_7b_budgets]
    grads_opt = [x.gradients_gb + x.optimizer_states_gb for x in report.vram_7b_budgets]
    acts = [x.activations_gb for x in report.vram_7b_budgets]
    x_pos = np.arange(len(labels))
    ax1.bar(x_pos, weights, color="#145A46", label="Weights")
    ax1.bar(x_pos, grads_opt, bottom=weights, color="#E09F3E", label="Grads + Optimizer")
    ax1.bar(x_pos, acts, bottom=np.array(weights) + np.array(grads_opt), color="#5C80BC", label="Activations")
    ax1.axhline(16.0, color="#C1121F", linestyle="--", linewidth=1.5, label="Colab T4 (16 GB)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("VRAM (GB)")
    ax1.set_title("7.6B LLM VRAM Budget (Full vs QLoRA)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    # Panel 3: Live PEFT LoRA Training Loss Curve (with 4D Packing Annotation)
    ax2 = axes[2]
    steps = np.arange(1, len(artifacts["loss_history"]) + 1)
    ax2.plot(steps, artifacts["loss_history"], marker="o", markersize=4, color="#1D3557", linewidth=2.2)
    ax2.set_title("PEFT LoRA SFT Loss (-100 Masked + 4D Pack)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("AdamW Step")
    ax2.set_ylabel("Assistant-Only Cross-Entropy Loss")
    ax2.grid(alpha=0.25)
    ax2.text(
        0.04,
        0.10,
        f"Naive pack bleed: {report.packing_audit.naive_cross_doc_max_diff:.2e}\n"
        f"4D block-diag bleed: {report.packing_audit.isolated_4d_cross_doc_max_diff:.2e}\n"
        f"Merge parity diff: {report.merge_unload_max_diff:.2e}",
        transform=ax2.transAxes,
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F1FAEE", "edgecolor": "#457B9D"},
    )

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Track 04 / Station 11 PEFT LoRA & Corpus Curation Lab")
    parser.add_argument("--out", type=str, default="", help="Optional path to save diagnostic PNG.")
    args = parser.parse_args()

    report, artifacts = run_peft_lora_lab()
    print(report.model_dump_json(indent=2))
    if args.out:
        matplotlib.use("Agg")
        fig = plot_peft_lora_diagnostics(report, artifacts, out_path=Path(args.out))
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
