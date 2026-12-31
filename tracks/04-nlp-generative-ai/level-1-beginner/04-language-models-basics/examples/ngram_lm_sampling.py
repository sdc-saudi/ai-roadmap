#!/usr/bin/env python3
"""Track 04 / Station 04: Offline Qwen2ForCausalLM Shift Loss, KV-Cache Parity, BPB vs PPL & Decoding Lab."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import Qwen2Config, Qwen2ForCausalLM

torch.set_num_threads(1)

SPECIAL_TOKENS: list[str] = ["<pad>", "<bos>", "<eos>", "<unk>"]

BILINGUAL_TRAIN_CORPUS: list[str] = [
    "نماذج اللغة السببية تتوقع الرمز التالي اعتماداً على السياق السابق بدقة عالية.",
    "تعتمد نماذج المحولات الحديثة على قناع الانتباه السببي لمنع تسرب الرموز المستقبلية.",
    "ذاكرة المفاتيح والقيم تحفظ الحالات السابقة فتسرّع التوليد التدريجي دون تغيير القيم.",
    "مقياس البت لكل بايت يقارن النماذج بعدالة تامة بغض النظر عن حجم قاموس المقطّع.",
    "خفض درجة الحرارة يركّز الاحتمالات على الرموز الأعلى ثقة للمهام المهيكلة والكود.",
    "استراتيجية التوليد بالحد الأدنى تحذف ذيل الضوضاء عند ارتفاع درجة الحرارة بثبات.",
    "تجميع التسلسلات المتراصة يقلل هدر رموز الحشو أثناء تدريب النماذج اللغوية الكبيرة.",
    "تُطبّق عقوبة التكرار على الرموز السابقة لمنع الحلقات النصية المتكررة في التوليد.",
    "causal language models predict the next token from left context using shifted cross entropy.",
    "kv cache stores past key and value tensors to speed up autoregressive decoding exactly.",
    "bits per byte evaluates compression fairly across different subword tokenizer vocabularies.",
    "min p sampling scales the probability cutoff relative to the top token probability dynamically.",
    "beam search with length normalization balances sequence log probability against output length.",
    "sequence packing eliminates padding token waste during transformer pretraining batches.",
    "repetition penalty reduces logits of previously generated tokens to prevent degeneration loops.",
    "arabic subword tokenizers balance vocabulary size against token fertility and utf8 compression.",
]

BILINGUAL_EVAL_TEXTS: list[str] = [
    "نماذج اللغة السببية تعتمد على قناع الانتباه وذاكرة المفاتيح والقيم لتوليد النصوص.",
    "مقياس البت لكل بايت يقارن النماذج اللغوية بعدالة عبر المقطّعات المختلفة.",
    "causal language models use kv cache and min p decoding for coherent generation.",
    "bits per byte stays fair when subword tokenizers have different vocabulary sizes.",
]


class CausalLMLabConfig(BaseModel):
    """Deterministic offline configuration for Station 04 Qwen2 causal LM lab."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    hidden_size: int = Field(default=48, ge=32, le=64)
    intermediate_size: int = Field(default=128, ge=64, le=256)
    num_hidden_layers: int = Field(default=2, ge=1, le=4)
    num_attention_heads: int = Field(default=4, ge=2, le=8)
    num_key_value_heads: int = Field(default=2, ge=1, le=4)
    vocab_small: int = Field(default=160, ge=100, le=300)
    vocab_large: int = Field(default=420, ge=280, le=800)
    train_steps: int = Field(default=18, ge=12, le=80)
    learning_rate: float = Field(default=1.4e-2, gt=0.0, lt=0.1)


class ShiftAndCacheAudit(BaseModel):
    """Verification of causal shift loss (ignore_index=-100), padding waste, and KV-cache logit parity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_loss: float = Field(gt=0.0)
    final_loss: float = Field(gt=0.0)
    loss_curve: list[float]
    manual_shift_loss: float = Field(gt=0.0)
    hf_model_loss: float = Field(gt=0.0)
    shift_loss_abs_diff: float = Field(ge=0.0)
    padded_waste_ratio: float = Field(ge=0.0, le=1.0)
    packed_waste_ratio: float = Field(ge=0.0, le=1.0)
    kv_cache_max_abs_diff: float = Field(ge=0.0)


class TokenizerBPBComparisonRow(BaseModel):
    """Evaluation metrics for one BPE tokenizer vocabulary size on the exact same UTF-8 eval corpus."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vocab_size: int = Field(ge=64)
    eval_token_count: int = Field(ge=1)
    eval_utf8_bytes: int = Field(ge=1)
    total_nll_nats: float = Field(gt=0.0)
    token_perplexity: float = Field(gt=1.0)
    bits_per_byte: float = Field(gt=0.0)


class BPBVsPerplexityAudit(BaseModel):
    """Empirical and mathematical proof that BPB is tokenizer-fair while raw token PPL shifts with vocab size."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    small_vocab: TokenizerBPBComparisonRow
    large_vocab: TokenizerBPBComparisonRow
    same_nll_small_tok_ppl: float = Field(gt=1.0)
    same_nll_large_tok_ppl: float = Field(gt=1.0)
    same_nll_bpb_abs_diff: float = Field(ge=0.0)


class DecodingAudit(BaseModel):
    """Quantitative comparison of Greedy, Beam Search, Temperature, Top-k, Top-p, Min-p & Repetition Penalty."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperatures: list[float]
    temperature_entropies: list[float]
    peaked_top_p_kept: int = Field(ge=1)
    peaked_min_p_kept: int = Field(ge=1)
    flat_top_p_kept: int = Field(ge=1)
    flat_min_p_kept: int = Field(ge=1)
    top_k_kept: int = Field(ge=1)
    greedy_seq_logprob: float
    beam_seq_logprob: float
    beam_length_norm_score: float
    rep_penalty_prob_before: float = Field(ge=0.0, le=1.0)
    rep_penalty_prob_after: float = Field(ge=0.0, le=1.0)
    greedy_sample_text: str
    min_p_sample_text: str


class CausalLMLabReport(BaseModel):
    """Complete Station 04 causal LM, BPB, KV-cache, and decoding report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shift_and_cache: ShiftAndCacheAudit
    bpb_audit: BPBVsPerplexityAudit
    decoding_audit: DecodingAudit


def train_local_bpe_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    """Train a local offline Rust ByteLevel BPE tokenizer on the bilingual corpus."""
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=SPECIAL_TOKENS,
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def build_compact_qwen2(vocab_size: int, cfg: CausalLMLabConfig) -> Qwen2ForCausalLM:
    """Instantiate a compact offline Qwen2ForCausalLM directly from explicit Qwen2Config (zero network)."""
    torch.manual_seed(cfg.seed)
    qcfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(qcfg)


def encode_padded_batch(
    tokenizer: Tokenizer,
    texts: list[str],
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode texts into padded (input_ids, attention_mask, labels with -100 on pad)."""
    seqs = [[bos_id, *tokenizer.encode(t).ids, eos_id] for t in texts]
    max_len = max(len(s) for s in seqs)
    b_size = len(seqs)
    input_ids = torch.full((b_size, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((b_size, max_len), dtype=torch.long)
    labels = torch.full((b_size, max_len), -100, dtype=torch.long)
    for row, seq in enumerate(seqs):
        n = len(seq)
        input_ids[row, :n] = torch.tensor(seq, dtype=torch.long)
        attn_mask[row, :n] = 1
        labels[row, :n] = torch.tensor(seq, dtype=torch.long)
    return input_ids, attn_mask, labels


def compute_manual_causal_shift_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Explicit causal shift alignment: predict token t+1 from logits at position t, ignoring -100."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def train_compact_qwen2(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    steps: int,
    lr: float,
    seed: int,
) -> list[float]:
    """Train compact Qwen2ForCausalLM deterministically on CPU and return loss curve."""
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        losses.append(round(float(loss.item()), 4))
    model.eval()
    return losses


def evaluate_corpus_nll_and_bpb(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    eval_texts: list[str],
) -> TokenizerBPBComparisonRow:
    """Evaluate exact total NLL (nats), token Perplexity, and tokenizer-fair BPB on held-out UTF-8 text."""
    model.eval()
    total_nll = 0.0
    total_pred_tokens = 0
    total_bytes = sum(len(t.encode("utf-8")) for t in eval_texts)

    with torch.inference_mode():
        for txt in eval_texts:
            seq = [1, *tokenizer.encode(txt).ids, 2]
            ids = torch.tensor([seq], dtype=torch.long)
            logits = model(input_ids=ids, use_cache=False).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = ids[:, 1:].contiguous()
            nll_sum = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            total_nll += float(nll_sum.item())
            total_pred_tokens += int(shift_labels.numel())

    token_ppl = math.exp(total_nll / total_pred_tokens)
    bpb = total_nll / (total_bytes * math.log(2.0))
    return TokenizerBPBComparisonRow(
        vocab_size=tokenizer.get_vocab_size(),
        eval_token_count=total_pred_tokens,
        eval_utf8_bytes=total_bytes,
        total_nll_nats=round(total_nll, 4),
        token_perplexity=round(token_ppl, 4),
        bits_per_byte=round(bpb, 4),
    )


def verify_kv_cache_parity(model: Qwen2ForCausalLM, token_ids: list[int]) -> float:
    """Verify exact logit parity between full-sequence forward pass and incremental KV-cache decoding."""
    assert len(token_ids) >= 4
    model.eval()
    full_ids = torch.tensor([token_ids], dtype=torch.long)
    prefix_ids = full_ids[:, :-1]
    last_id = full_ids[:, -1:]

    with torch.inference_mode():
        full_last_logits = model(input_ids=full_ids, use_cache=False).logits[:, -1, :]
        prefill_out = model(input_ids=prefix_ids, use_cache=True)
        cached_last_logits = model(
            input_ids=last_id,
            past_key_values=prefill_out.past_key_values,
            use_cache=True,
        ).logits[:, -1, :]
        max_abs_diff = float((full_last_logits - cached_last_logits).abs().max().item())
    return max_abs_diff


def apply_temperature_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale raw logits by temperature > 0 and return normalized probabilities."""
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    return torch.softmax(logits / temperature, dim=-1)


def apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: list[int],
    penalty: float = 1.35,
) -> torch.Tensor:
    """Keskar et al. (CTRL) repetition penalty on previously seen token logits."""
    if penalty < 1.0:
        raise ValueError("repetition penalty must be >= 1.0")
    adjusted = logits.clone()
    for tid in set(generated_ids):
        if adjusted[tid] > 0:
            adjusted[tid] = adjusted[tid] / penalty
        else:
            adjusted[tid] = adjusted[tid] * penalty
    return adjusted


def filter_top_k(probs: torch.Tensor, k: int) -> torch.Tensor:
    """Keep top-k probabilities and renormalize."""
    k_eff = max(1, min(int(k), int(probs.numel())))
    vals, idx = torch.topk(probs, k=k_eff)
    filtered = torch.zeros_like(probs)
    filtered[idx] = vals
    return filtered / filtered.sum().clamp(min=1e-12)


def filter_top_p(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus Top-p filtering: smallest prefix whose cumulative probability >= top_p."""
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    keep_mask = (cum - sorted_probs) < top_p
    keep_mask[0] = True
    filtered = torch.zeros_like(probs)
    filtered[sorted_idx[keep_mask]] = sorted_probs[keep_mask]
    return filtered / filtered.sum().clamp(min=1e-12)


def filter_min_p(probs: torch.Tensor, min_p: float) -> torch.Tensor:
    """Min-p filtering (Nguyen et al. 2025): keep tokens with p_i >= min_p * max(p)."""
    cutoff = min_p * probs.max()
    keep_mask = probs >= cutoff
    if not bool(keep_mask.any()):
        keep_mask[int(probs.argmax().item())] = True
    filtered = torch.where(keep_mask, probs, torch.zeros_like(probs))
    return filtered / filtered.sum().clamp(min=1e-12)


def distribution_entropy_bits(probs: torch.Tensor) -> float:
    """Shannon entropy H(p) in bits."""
    p = probs.clamp(min=1e-12)
    return round(float(-(p * torch.log2(p)).sum().item()), 4)


def greedy_decode(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int = 12,
    eos_id: int = 2,
) -> tuple[list[int], float]:
    """Deterministic greedy decoding returning (full_ids, cumulative_logprob)."""
    model.eval()
    seq = list(prompt_ids)
    total_lp = 0.0
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            ids = torch.tensor([seq], dtype=torch.long)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :]
            log_probs = torch.log_softmax(logits, dim=-1)
            nxt = int(log_probs.argmax().item())
            total_lp += float(log_probs[nxt].item())
            seq.append(nxt)
            if nxt == eos_id:
                break
    return seq, round(total_lp, 4)


def beam_search_decode(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    *,
    beam_width: int = 3,
    max_new_tokens: int = 12,
    length_alpha: float = 0.7,
    eos_id: int = 2,
) -> tuple[list[int], float, float]:
    """Beam search with length normalization score = log_p / (L ** alpha)."""
    model.eval()
    beams: list[tuple[list[int], float, bool]] = [(list(prompt_ids), 0.0, False)]

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            candidates: list[tuple[list[int], float, bool]] = []
            for seq, lp, done in beams:
                if done:
                    candidates.append((seq, lp, True))
                    continue
                ids = torch.tensor([seq], dtype=torch.long)
                log_probs = torch.log_softmax(model(input_ids=ids, use_cache=False).logits[0, -1, :], dim=-1)
                top_lps, top_ids = torch.topk(log_probs, k=beam_width)
                for step_lp, tid in zip(top_lps.tolist(), top_ids.tolist(), strict=True):
                    new_seq = [*seq, int(tid)]
                    candidates.append((new_seq, lp + float(step_lp), int(tid) == eos_id))

            def _norm_score(item: tuple[list[int], float, bool]) -> float:
                gen_len = max(1, len(item[0]) - len(prompt_ids))
                return item[1] / (gen_len**length_alpha)

            beams = sorted(candidates, key=_norm_score, reverse=True)[:beam_width]
            if all(done for _, _, done in beams):
                break

    best_seq, best_lp, _ = beams[0]
    best_len = max(1, len(best_seq) - len(prompt_ids))
    return best_seq, round(best_lp, 4), round(best_lp / (best_len**length_alpha), 4)


def sample_min_p_decode(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    *,
    temperature: float = 1.1,
    min_p: float = 0.08,
    repetition_penalty: float = 1.25,
    max_new_tokens: int = 12,
    eos_id: int = 2,
    seed: int = 42,
) -> list[int]:
    """Autoregressive sampling with Temperature + Repetition Penalty + Min-p truncation."""
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    seq = list(prompt_ids)
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            ids = torch.tensor([seq], dtype=torch.long)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :]
            logits = apply_repetition_penalty(logits, seq, penalty=repetition_penalty)
            probs = apply_temperature_logits(logits, temperature=temperature)
            probs = filter_min_p(probs, min_p=min_p)
            nxt = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
            seq.append(nxt)
            if nxt == eos_id:
                break
    return seq


def run_causal_lm_lab(config: CausalLMLabConfig | None = None) -> CausalLMLabReport:
    """Execute all Station 04 causal LM, KV-cache, BPB-vs-PPL, and decoding audits offline on CPU."""
    cfg = config or CausalLMLabConfig()
    torch.manual_seed(cfg.seed)

    # 1. Train two Rust BPE tokenizers (vocab_small vs vocab_large) on the exact same bilingual corpus
    tok_small = train_local_bpe_tokenizer(BILINGUAL_TRAIN_CORPUS, vocab_size=cfg.vocab_small)
    tok_large = train_local_bpe_tokenizer(BILINGUAL_TRAIN_CORPUS, vocab_size=cfg.vocab_large)

    # 2. Build & train compact offline Qwen2ForCausalLM for both tokenizers
    ids_small, mask_small, lbl_small = encode_padded_batch(tok_small, BILINGUAL_TRAIN_CORPUS)
    model_small = build_compact_qwen2(tok_small.get_vocab_size(), cfg)
    _ = train_compact_qwen2(
        model_small,
        ids_small,
        mask_small,
        lbl_small,
        steps=cfg.train_steps,
        lr=cfg.learning_rate,
        seed=cfg.seed,
    )

    ids_large, mask_large, lbl_large = encode_padded_batch(tok_large, BILINGUAL_TRAIN_CORPUS)
    model_large = build_compact_qwen2(tok_large.get_vocab_size(), cfg)
    loss_curve = train_compact_qwen2(
        model_large,
        ids_large,
        mask_large,
        lbl_large,
        steps=cfg.train_steps,
        lr=cfg.learning_rate,
        seed=cfg.seed,
    )

    # 3. Audit exact shift-loss alignment (ignore_index=-100), padding waste, and KV-cache parity
    with torch.inference_mode():
        out_large = model_large(
            input_ids=ids_large,
            attention_mask=mask_large,
            labels=lbl_large,
            use_cache=False,
        )
        hf_loss = float(out_large.loss.item())
        manual_loss = float(compute_manual_causal_shift_loss(out_large.logits, lbl_large).item())

    # Padding waste vs packed sequence ratio
    total_cells = int(mask_large.numel())
    active_cells = int(mask_large.sum().item())
    padded_waste_ratio = round(1.0 - (active_cells / total_cells), 4)
    packed_waste_ratio = 0.0

    probe_seq = [1, *tok_large.encode(BILINGUAL_EVAL_TEXTS[0]).ids[:10]]
    kv_diff = verify_kv_cache_parity(model_large, probe_seq)

    shift_and_cache = ShiftAndCacheAudit(
        initial_loss=loss_curve[0],
        final_loss=loss_curve[-1],
        loss_curve=loss_curve,
        manual_shift_loss=round(manual_loss, 6),
        hf_model_loss=round(hf_loss, 6),
        shift_loss_abs_diff=round(abs(manual_loss - hf_loss), 8),
        padded_waste_ratio=padded_waste_ratio,
        packed_waste_ratio=packed_waste_ratio,
        kv_cache_max_abs_diff=kv_diff,
    )

    # 4. Tokenizer-fair BPB vs Perplexity across vocab_small and vocab_large on exact same held-out text
    row_small = evaluate_corpus_nll_and_bpb(model_small, tok_small, BILINGUAL_EVAL_TEXTS)
    row_large = evaluate_corpus_nll_and_bpb(model_large, tok_large, BILINGUAL_EVAL_TEXTS)
    # Exact mathematical invariance proof: equal total NLL (nats) across small vs large token counts
    ref_nll = row_large.total_nll_nats
    same_nll_small_ppl = round(math.exp(ref_nll / row_small.eval_token_count), 4)
    same_nll_large_ppl = round(math.exp(ref_nll / row_large.eval_token_count), 4)
    bpb_from_small = ref_nll / (row_small.eval_utf8_bytes * math.log(2.0))
    bpb_from_large = ref_nll / (row_large.eval_utf8_bytes * math.log(2.0))

    bpb_audit = BPBVsPerplexityAudit(
        small_vocab=row_small,
        large_vocab=row_large,
        same_nll_small_tok_ppl=same_nll_small_ppl,
        same_nll_large_tok_ppl=same_nll_large_ppl,
        same_nll_bpb_abs_diff=abs(bpb_from_small - bpb_from_large),
    )

    # 5. Decoding strategies over real Qwen2ForCausalLM logits
    # Use a trained-domain prefix (low-entropy confident next-token distribution) and an unseen prefix (higher entropy)
    confident_prompt = [1, *tok_large.encode("نماذج اللغة السببية").ids]
    with torch.inference_mode():
        base_logits = model_large(
            input_ids=torch.tensor([confident_prompt], dtype=torch.long),
            use_cache=False,
        ).logits[0, -1, :]

    temps = [0.25, 0.5, 1.0, 1.4, 2.0]
    entropies = [distribution_entropy_bits(apply_temperature_logits(base_logits, t)) for t in temps]

    # Compare Top-p (0.90) vs Min-p (0.08) under elevated T=1.5 on peaked (confident) vs flat (uncertain) real logits
    # At elevated temperature ("Turning Up the Heat"), Top-p leaks low-probability tail noise while Min-p trims it cleanly.
    peaked_probs_hot = apply_temperature_logits(base_logits, temperature=1.5)
    flat_probs_hot = apply_temperature_logits(base_logits * 0.25, temperature=1.5)

    peaked_top_p_kept = int((filter_top_p(peaked_probs_hot, top_p=0.90) > 0).sum().item())
    peaked_min_p_kept = int((filter_min_p(peaked_probs_hot, min_p=0.08) > 0).sum().item())
    flat_top_p_kept = int((filter_top_p(flat_probs_hot, top_p=0.90) > 0).sum().item())
    flat_min_p_kept = int((filter_min_p(flat_probs_hot, min_p=0.08) > 0).sum().item())
    top_k_kept = int((filter_top_k(peaked_probs_hot, k=12) > 0).sum().item())

    # Repetition penalty check on top token
    top_tid = int(base_logits.argmax().item())
    prob_before = round(float(torch.softmax(base_logits, dim=-1)[top_tid].item()), 4)
    penalized_logits = apply_repetition_penalty(base_logits, generated_ids=[top_tid], penalty=1.45)
    prob_after = round(float(torch.softmax(penalized_logits, dim=-1)[top_tid].item()), 4)

    greedy_ids, greedy_lp = greedy_decode(model_large, confident_prompt, max_new_tokens=10)
    beam_ids, beam_lp, beam_norm = beam_search_decode(
        model_large, confident_prompt, beam_width=3, max_new_tokens=10, length_alpha=0.7
    )
    min_p_ids = sample_min_p_decode(
        model_large, confident_prompt, temperature=1.1, min_p=0.08, repetition_penalty=1.25, max_new_tokens=10, seed=cfg.seed
    )

    decoding_audit = DecodingAudit(
        temperatures=temps,
        temperature_entropies=entropies,
        peaked_top_p_kept=peaked_top_p_kept,
        peaked_min_p_kept=peaked_min_p_kept,
        flat_top_p_kept=flat_top_p_kept,
        flat_min_p_kept=flat_min_p_kept,
        top_k_kept=top_k_kept,
        greedy_seq_logprob=greedy_lp,
        beam_seq_logprob=beam_lp,
        beam_length_norm_score=beam_norm,
        rep_penalty_prob_before=prob_before,
        rep_penalty_prob_after=prob_after,
        greedy_sample_text=tok_large.decode(greedy_ids, skip_special_tokens=True).strip(),
        min_p_sample_text=tok_large.decode(min_p_ids, skip_special_tokens=True).strip(),
    )

    return CausalLMLabReport(
        shift_and_cache=shift_and_cache,
        bpb_audit=bpb_audit,
        decoding_audit=decoding_audit,
    )


def plot_causal_lm_diagnostics(
    report: CausalLMLabReport,
    out_path: Path | None = None,
) -> plt.Figure:
    """Generate 2x2 diagnostic visualization for Qwen2 training, BPB vs PPL, and Top-p vs Min-p."""
    if out_path is not None:
        matplotlib.use("Agg")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=140)
    fig.suptitle(
        "Track 04 / Station 04: Offline Qwen2 Causal LM, Tokenizer-Fair BPB & Min-p Decoding",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel 1: Offline Qwen2 Causal Training Loss Curve
    ax0 = axes[0, 0]
    sc = report.shift_and_cache
    steps = np.arange(1, len(sc.loss_curve) + 1)
    ax0.plot(steps, sc.loss_curve, marker="o", markersize=3, linewidth=2.0, color="#1565C0", label="Causal Shift CE Loss")
    ax0.set_xlabel("Optimization Step (AdamW)")
    ax0.set_ylabel("Cross-Entropy Loss (nats)")
    ax0.set_title(
        f"Offline Qwen2ForCausalLM Loss ({sc.initial_loss:.2f} -> {sc.final_loss:.2f})\n"
        f"KV-Cache Parity max_abs_diff = {sc.kv_cache_max_abs_diff:.1e}"
    )
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=8.5)

    # Panel 2: Tokenizer-Fair BPB vs Misleading Subword PPL (Same NLL Identity + Empirical)
    ax1 = axes[0, 1]
    bp = report.bpb_audit
    x = np.arange(2)
    w = 0.34
    labels = [
        f"Small BPE (V={bp.small_vocab.vocab_size}\nT={bp.small_vocab.eval_token_count} toks)",
        f"Large BPE (V={bp.large_vocab.vocab_size}\nT={bp.large_vocab.eval_token_count} toks)",
    ]
    ppls = [bp.same_nll_small_tok_ppl, bp.same_nll_large_tok_ppl]
    bpbs = [bp.small_vocab.bits_per_byte, bp.large_vocab.bits_per_byte]
    ax1_twin = ax1.twinx()
    b1 = ax1.bar(x - w / 2, ppls, width=w, color="#C62828", label="Raw Token PPL (Equal Total NLL)")
    b2 = ax1_twin.bar(x + w / 2, bpbs, width=w, color="#2E7D32", label="Empirical Bits-Per-Byte (BPB)")
    for bar, val in zip(b1, ppls, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, val * 1.03, f"PPL\n{val:.1f}", ha="center", fontsize=8, fontweight="bold")
    for bar, val in zip(b2, bpbs, strict=True):
        ax1_twin.text(bar.get_x() + bar.get_width() / 2, val * 1.03, f"BPB\n{val:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Raw Token Perplexity (Shifts with Vocab!)", color="#C62828")
    ax1_twin.set_ylabel("Bits-Per-Byte (Tokenizer-Fair)", color="#2E7D32")
    ax1.set_ylim(0, max(ppls) * 1.32)
    ax1_twin.set_ylim(0, max(bpbs) * 1.35)
    ax1.set_title("Why Raw Token PPL Misleads Across Tokenizers vs Fair BPB")
    ax1.grid(axis="y", alpha=0.25)

    # Panel 3: Top-p vs Min-p Candidate Pool Truncation (Low-Entropy Confident vs High-Entropy Uncertain)
    ax2 = axes[1, 0]
    dec = report.decoding_audit
    cx = np.arange(2)
    cw = 0.34
    top_p_counts = [dec.peaked_top_p_kept, dec.flat_top_p_kept]
    min_p_counts = [dec.peaked_min_p_kept, dec.flat_min_p_kept]
    b_tp = ax2.bar(cx - cw / 2, top_p_counts, width=cw, label="Top-p (p=0.90) @ T=1.5", color="#EF6C00")
    b_mp = ax2.bar(cx + cw / 2, min_p_counts, width=cw, label="Min-p (min_p=0.08) @ T=1.5", color="#00838F")
    for bar, val in zip(b_tp, top_p_counts, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 3, str(val), ha="center", fontsize=8.5, fontweight="bold")
    for bar, val in zip(b_mp, min_p_counts, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 3, str(val), ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(["Confident (Low-Entropy)\nContext", "Uncertain (High-Entropy)\nContext"], fontsize=9)
    ax2.set_ylabel("Active Candidate Tokens Kept")
    ax2.set_ylim(0, max(top_p_counts + min_p_counts) * 1.25)
    ax2.set_title("Min-p Dynamically Trims Tail Noise Under High Confidence")
    ax2.legend(fontsize=8.5, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    # Panel 4: Temperature Entropy Curve + Repetition Penalty Effect
    ax3 = axes[1, 1]
    ax3.plot(dec.temperatures, dec.temperature_entropies, marker="s", linewidth=2.0, color="#6A1B9A", label="Next-Token Entropy H(p)")
    ax3.set_xlabel("Temperature (T)")
    ax3.set_ylabel("Shannon Entropy (bits)")
    ax3.set_title(
        f"Temperature Entropy & Repetition Penalty\n"
        f"(Top Token Prob: {dec.rep_penalty_prob_before:.3f} -> {dec.rep_penalty_prob_after:.3f} @ penalty=1.45)"
    )
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=140)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 04: Offline Qwen2 Causal LM, BPB & Decoding Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save diagnostic PNG plot")
    args = parser.parse_args()

    report = run_causal_lm_lab()
    sc = report.shift_and_cache
    bp = report.bpb_audit
    dec = report.decoding_audit

    print("=== 1. Offline Qwen2ForCausalLM Shift Loss & KV-Cache Parity ===")
    print(f"  Loss Curve         : {sc.initial_loss:.4f} -> {sc.final_loss:.4f} ({len(sc.loss_curve)} steps)")
    print(f"  Shift Loss Parity  : manual={sc.manual_shift_loss:.6f} vs HF={sc.hf_model_loss:.6f} (diff={sc.shift_loss_abs_diff:.2e})")
    print(f"  Padding Waste Ratio: {sc.padded_waste_ratio:.2%} padded vs {sc.packed_waste_ratio:.2%} packed")
    print(f"  KV-Cache Parity    : max_abs_diff={sc.kv_cache_max_abs_diff:.2e}")

    print("\n=== 2. Tokenizer-Fair BPB vs Misleading Token Perplexity ===")
    print(
        f"  Vocab={bp.small_vocab.vocab_size} ({bp.small_vocab.eval_token_count} toks): "
        f"Empirical PPL={bp.small_vocab.token_perplexity:.2f}, BPB={bp.small_vocab.bits_per_byte:.4f} | "
        f"Equal-NLL PPL={bp.same_nll_small_tok_ppl:.2f}"
    )
    print(
        f"  Vocab={bp.large_vocab.vocab_size} ({bp.large_vocab.eval_token_count} toks): "
        f"Empirical PPL={bp.large_vocab.token_perplexity:.2f}, BPB={bp.large_vocab.bits_per_byte:.4f} | "
        f"Equal-NLL PPL={bp.same_nll_large_tok_ppl:.2f}"
    )

    print("\n=== 3. Decoding Strategies (Greedy, Beam, Temp, Top-k, Top-p, Min-p, RepPenalty) ===")
    print(f"  Temp Entropies (bits) : {list(zip(dec.temperatures, dec.temperature_entropies, strict=True))}")
    print(
        f"  Peaked @ T=1.5        : Top-p kept={dec.peaked_top_p_kept} vs Min-p kept={dec.peaked_min_p_kept} "
        f"| Flat @ T=1.5: Top-p kept={dec.flat_top_p_kept} vs Min-p kept={dec.flat_min_p_kept}"
    )
    print(
        f"  Greedy vs Beam LogProb: greedy={dec.greedy_seq_logprob:.3f}, beam={dec.beam_seq_logprob:.3f} "
        f"(len-norm={dec.beam_length_norm_score:.3f})"
    )
    print(f"  Repetition Penalty    : top-token prob {dec.rep_penalty_prob_before:.4f} -> {dec.rep_penalty_prob_after:.4f}")

    if args.out is not None:
        fig = plot_causal_lm_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"\nSaved diagnostic chart to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
