#!/usr/bin/env python3
"""Station 08 Lab: Offline Qwen2ForCausalLM + transformers.LogitsProcessor FSM Constrained Decoding & Pydantic v2."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Literal

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LogitsProcessor, LogitsProcessorList, Qwen2Config, Qwen2ForCausalLM

torch.set_num_threads(1)

# Schema vocabulary atoms + realistic prose/markdown distractors that unconstrained LLMs emit
JSON_PUNCT_TOKENS = ["{", "}", ":", ","]
FIELD_KEY_TOKENS = ['"intent"', '"language"', '"priority"', '"confidence"', '"department"']
INTENT_VALUE_TOKENS = ['"rag_query"', '"summarization"', '"classification"', '"ner_extraction"']
LANGUAGE_VALUE_TOKENS = ['"ar"', '"en"']
PRIORITY_VALUE_TOKENS = ['"low"', '"medium"', '"high"']
CONFIDENCE_VALUE_TOKENS = ["0.64", "0.78", "0.85", "0.92", "0.96"]
DEPARTMENT_VALUE_TOKENS = [
    '"ai_platform"',
    '"data_gov"',
    '"cloud_ops"',
    '"منصة_الذكاء"',
    '"حوكمة_البيانات"',
]
PROMPT_AND_DISTRACTOR_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "```json",
    "```",
    "Sure",
    "Here",
    "is",
    "the",
    "JSON",
    "مرحباً",
    "بالتأكيد",
    "النتيجة",
    "تصنيف",
    "تذكرة",
    "استرجاع",
    "ملخص",
    "عربي",
    "إنجليزي",
    "classify",
    "ticket",
    "rag",
    "summarize",
    "ner",
    "arabic",
    "english",
    '"unknown_intent"',
    '"invalid_dept"',
    "1.45",
    "-0.30",
    "null",
    "true",
    "extra_key",
]


class EnterpriseTicketExtraction(BaseModel):
    """Strict Pydantic v2 contract with extra='forbid' enforced at decode time by the FSM."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal["rag_query", "summarization", "classification", "ner_extraction"]
    language: Literal["ar", "en"]
    priority: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0.0, le=1.0)
    department: Literal["ai_platform", "data_gov", "cloud_ops", "منصة_الذكاء", "حوكمة_البيانات"]


class ConstrainedDecodingLabConfig(BaseModel):
    """Deterministic configuration for offline Station 08 FSM Constrained Decoding lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    hidden_size: int = Field(default=48, ge=16, le=256)
    intermediate_size: int = Field(default=128, ge=32, le=1024)
    num_hidden_layers: int = Field(default=2, ge=1, le=6)
    num_attention_heads: int = Field(default=4, ge=1, le=8)
    num_key_value_heads: int = Field(default=2, ge=1, le=8)
    num_eval_runs: int = Field(default=10, ge=4, le=30)
    min_p: float = Field(default=0.08, gt=0.0, lt=1.0)
    temperature: float = Field(default=0.9, gt=0.0, le=3.0)


class MaskingLatencyPoint(BaseModel):
    """Single vocabulary-size point comparing precompiled bitmask lookup vs naive per-step regex scan."""

    model_config = ConfigDict(extra="forbid")

    vocab_size: int
    precompiled_us_per_step: float
    naive_regex_us_per_step: float
    speedup_x: float


class ConstrainedDecodingLabReport(BaseModel):
    """Full structured report returned by Station 08 offline constrained decoding lab."""

    model_config = ConfigDict(extra="forbid")

    vocab_size: int
    num_fsm_states: int
    num_eval_runs: int
    unconstrained_greedy_valid_rate: float
    unconstrained_min_p_valid_rate: float
    fsm_greedy_valid_rate: float
    fsm_min_p_valid_rate: float
    sample_unconstrained_output: str
    sample_fsm_json_output: str
    sample_fsm_parsed: EnterpriseTicketExtraction
    kv_cache_parity_max_diff: float
    disallowed_prob_mass_before_fsm: float
    disallowed_prob_mass_after_fsm: float
    allowed_prob_sum_after_fsm: float
    latency_curve: list[MaskingLatencyPoint]
    max_vocab_speedup_x: float


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_schema_tokenizer() -> tuple[Tokenizer, dict[str, int], dict[int, str]]:
    """Build a local Rust tokenizers.Tokenizer containing JSON grammar, Arabic/EN enums & distractors."""
    ordered_tokens = (
        PROMPT_AND_DISTRACTOR_TOKENS
        + JSON_PUNCT_TOKENS
        + FIELD_KEY_TOKENS
        + INTENT_VALUE_TOKENS
        + LANGUAGE_VALUE_TOKENS
        + PRIORITY_VALUE_TOKENS
        + CONFIDENCE_VALUE_TOKENS
        + DEPARTMENT_VALUE_TOKENS
    )
    vocab: dict[str, int] = {}
    for tok in ordered_tokens:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    id_to_tok = {idx: tok for tok, idx in vocab.items()}

    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return tokenizer, vocab, id_to_tok


def build_compact_qwen2_model(
    cfg: ConstrainedDecodingLabConfig,
    vocab: dict[str, int],
) -> Qwen2ForCausalLM:
    """Instantiate compact offline Qwen2ForCausalLM from explicit Qwen2Config (zero network calls)."""
    qwen_cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=128,
        bos_token_id=vocab["<bos>"],
        eos_token_id=vocab["<eos>"],
        pad_token_id=vocab["<pad>"],
        use_cache=True,
    )
    model = Qwen2ForCausalLM(qwen_cfg)
    # Bias lm_head slightly toward prose/markdown distractors (realistic chat-model behavior!)
    # so unconstrained generation visibly leaks markdown fences / conversational filler while
    # the FSM LogitsProcessor provably forces 100% valid JSON + Pydantic schema compliance.
    with torch.no_grad():
        for tok in ("```json", "Sure", "مرحباً", '"unknown_intent"', "1.45"):
            model.lm_head.weight[vocab[tok]] *= 1.35
    model.eval()
    return model


class EnterpriseJSONSchemaFSM:
    """Deterministic Finite-State Machine (FSM) with precompiled state -> token bitmask table."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.eos_id = vocab["<eos>"]

        # Linear deterministic JSON object schema states:
        # 0: '{'
        # 1: '"intent"'   2: ':'   3: intent_enum   4: ','
        # 5: '"language"' 6: ':'   7: lang_enum     8: ','
        # 9: '"priority"' 10: ':'  11: prio_enum    12: ','
        # 13: '"confidence"' 14: ':' 15: conf_num   16: ','
        # 17: '"department"' 18: ':' 19: dept_enum  20: '}'
        # 21: '<eos>' (accepting terminal state)
        self.state_allowed_tokens: list[list[str]] = [
            ["{"],
            ['"intent"'],
            [":"],
            list(INTENT_VALUE_TOKENS),
            [","],
            ['"language"'],
            [":"],
            list(LANGUAGE_VALUE_TOKENS),
            [","],
            ['"priority"'],
            [":"],
            list(PRIORITY_VALUE_TOKENS),
            [","],
            ['"confidence"'],
            [":"],
            list(CONFIDENCE_VALUE_TOKENS),
            [","],
            ['"department"'],
            [":"],
            list(DEPARTMENT_VALUE_TOKENS),
            ["}"],
            ["<eos>"],
        ]
        self.num_states = len(self.state_allowed_tokens)
        self.terminal_state = self.num_states - 1

        # Precompile O(1) state -> boolean allowed-token bitmask tensor (num_states, vocab_size)
        self.precompiled_masks = torch.zeros((self.num_states, self.vocab_size), dtype=torch.bool)
        for state_idx, tok_list in enumerate(self.state_allowed_tokens):
            for tok in tok_list:
                self.precompiled_masks[state_idx, vocab[tok]] = True

        # Regex patterns per state (used only for benchmarking naive per-step regex scan!)
        self.state_regexes: list[re.Pattern[str]] = [
            re.compile("^(?:" + "|".join(re.escape(t) for t in tok_list) + ")$")
            for tok_list in self.state_allowed_tokens
        ]

    def state_for_generated_count(self, num_generated: int) -> int:
        return min(num_generated, self.terminal_state)

    def get_allowed_mask(self, state: int, device: torch.device) -> torch.Tensor:
        return self.precompiled_masks[state].to(device=device)


class FSMConstrainedLogitsProcessor(LogitsProcessor):
    """Real Hugging Face transformers.LogitsProcessor enforcing FSM bitmasking at every decode step."""

    def __init__(self, fsm: EnterpriseJSONSchemaFSM, prompt_length: int) -> None:
        self.fsm = fsm
        self.prompt_length = prompt_length

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        generated_steps = max(0, int(input_ids.shape[1]) - self.prompt_length)
        state = self.fsm.state_for_generated_count(generated_steps)
        allowed_mask = self.fsm.get_allowed_mask(state, device=scores.device)
        masked_scores = scores.clone()
        masked_scores[:, ~allowed_mask] = float("-inf")
        return masked_scores


class MinPLogitsProcessor(LogitsProcessor):
    """Real transformers.LogitsProcessor implementing Min-p truncation (Nguyen et al. 2025)."""

    def __init__(self, min_p: float = 0.08, temperature: float = 1.0) -> None:
        if not (0.0 < min_p < 1.0):
            raise ValueError("min_p must be strictly between 0 and 1.")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self.min_p = min_p
        self.temperature = temperature

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scaled = scores / self.temperature
        probs = torch.softmax(scaled, dim=-1)
        max_probs = probs.max(dim=-1, keepdim=True).values
        keep = probs >= (self.min_p * max_probs)
        # Always preserve top-1 valid token to prevent empty support
        top_idx = torch.argmax(scaled, dim=-1, keepdim=True)
        keep.scatter_(1, top_idx, True)
        return scaled.masked_fill(~keep, float("-inf"))


def decode_tokens_to_text(token_ids: list[int], id_to_tok: dict[int, str], eos_id: int) -> str:
    """Reconstruct raw string from generated token IDs stopping cleanly at <eos>."""
    parts: list[str] = []
    for tid in token_ids:
        if tid == eos_id:
            break
        parts.append(id_to_tok.get(tid, "<unk>"))
    return " ".join(parts)


def validate_structured_json(raw_text: str) -> tuple[bool, EnterpriseTicketExtraction | None, str]:
    """Parse raw JSON and validate strictly against Pydantic v2 (extra='forbid')."""
    try:
        payload = json.loads(raw_text)
        parsed = EnterpriseTicketExtraction.model_validate(payload)
        return True, parsed, "ok"
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        return False, None, type(exc).__name__


def generate_with_qwen2(
    model: Qwen2ForCausalLM,
    prompt_ids: torch.Tensor,
    eos_id: int,
    pad_id: int,
    max_new_tokens: int,
    logits_processor: LogitsProcessorList | None = None,
    do_sample: bool = False,
    seed: int = 42,
) -> list[int]:
    """Run real Qwen2ForCausalLM.generate with KV-Cache (use_cache=True) and optional LogitsProcessors."""
    torch.manual_seed(seed)
    attention_mask = torch.ones_like(prompt_ids)
    with torch.no_grad():
        out = model.generate(
            input_ids=prompt_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            logits_processor=logits_processor,
        )
    return [int(x) for x in out[0, prompt_ids.shape[1] :].tolist()]


def audit_kv_cache_parity_with_fsm(
    model: Qwen2ForCausalLM,
    prompt_ids: torch.Tensor,
    fsm: EnterpriseJSONSchemaFSM,
    steps: int = 6,
) -> float:
    """Verify exact numerical equivalence between incremental KV-Cache and full recompute under FSM masking."""
    prompt_len = int(prompt_ids.shape[1])
    fsm_proc = FSMConstrainedLogitsProcessor(fsm=fsm, prompt_length=prompt_len)

    cur_full = prompt_ids.clone()
    cur_cached = prompt_ids.clone()
    past_key_values = None
    max_diff = 0.0

    with torch.no_grad():
        for _ in range(steps):
            out_full = model(input_ids=cur_full, use_cache=False)
            logits_full = out_full.logits[:, -1, :]

            if past_key_values is None:
                out_cached = model(input_ids=cur_cached, use_cache=True)
            else:
                out_cached = model(
                    input_ids=cur_cached[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            logits_cached = out_cached.logits[:, -1, :]
            past_key_values = out_cached.past_key_values

            masked_full = fsm_proc(cur_full, logits_full)
            masked_cached = fsm_proc(cur_cached, logits_cached)

            finite_mask = torch.isfinite(masked_full)
            step_diff = float((masked_full[finite_mask] - masked_cached[finite_mask]).abs().max().item())
            max_diff = max(max_diff, step_diff)

            next_tok = torch.argmax(masked_cached, dim=-1, keepdim=True)
            cur_full = torch.cat([cur_full, next_tok], dim=1)
            cur_cached = torch.cat([cur_cached, next_tok], dim=1)

    return round(max_diff, 7)


def audit_probability_redistribution(
    model: Qwen2ForCausalLM,
    prompt_ids: torch.Tensor,
    fsm: EnterpriseJSONSchemaFSM,
    vocab: dict[str, int],
) -> dict[str, Any]:
    """Measure raw vs FSM-masked probability distribution at decision state 3 (VAL_INTENT)."""
    # Prefix through '{', '"intent"', ':' -> next step is state 3 (INTENT_VALUE_TOKENS)
    prefix_extra = torch.tensor([[vocab["{"], vocab['"intent"'], vocab[":"]]], dtype=torch.long)
    full_ids = torch.cat([prompt_ids, prefix_extra], dim=1)
    fsm_proc = FSMConstrainedLogitsProcessor(fsm=fsm, prompt_length=int(prompt_ids.shape[1]))

    with torch.no_grad():
        raw_logits = model(input_ids=full_ids, use_cache=False).logits[:, -1, :]
        masked_logits = fsm_proc(full_ids, raw_logits)

    raw_probs = torch.softmax(raw_logits, dim=-1)[0]
    masked_probs = torch.softmax(masked_logits, dim=-1)[0]
    allowed_mask = fsm.get_allowed_mask(state=3, device=raw_logits.device)

    disallowed_before = float(raw_probs[~allowed_mask].sum().item())
    disallowed_after = float(masked_probs[~allowed_mask].sum().item())
    allowed_sum_after = float(masked_probs[allowed_mask].sum().item())

    tracked_tokens = list(INTENT_VALUE_TOKENS) + ["```json", "Sure", '"unknown_intent"', "مرحباً"]
    tracked_raw = [float(raw_probs[vocab[t]].item()) for t in tracked_tokens]
    tracked_masked = [float(masked_probs[vocab[t]].item()) for t in tracked_tokens]

    return {
        "disallowed_before": round(disallowed_before, 4),
        "disallowed_after": round(disallowed_after, 7),
        "allowed_sum_after": round(allowed_sum_after, 6),
        "tracked_tokens": tracked_tokens,
        "tracked_raw": tracked_raw,
        "tracked_masked": tracked_masked,
    }


def benchmark_mask_cache_vs_regex_scan(
    fsm: EnterpriseJSONSchemaFSM,
    id_to_tok: dict[int, str],
    vocab_sizes: tuple[int, ...] = (256, 512, 1024, 2048),
    num_steps: int = 40,
) -> list[MaskingLatencyPoint]:
    """Benchmark O(1) precompiled state->token bitmask lookup vs naive per-step regex scan over vocab."""
    base_tokens = [id_to_tok[i] for i in range(len(id_to_tok))]
    pattern = fsm.state_regexes[3]  # VAL_INTENT state
    points: list[MaskingLatencyPoint] = []

    for v_size in vocab_sizes:
        synth_vocab = [
            base_tokens[i] if i < len(base_tokens) else f"tok_{i}" for i in range(v_size)
        ]
        # Precompiled boolean mask
        precompiled = torch.tensor([bool(pattern.match(t)) for t in synth_vocab], dtype=torch.bool)
        scores = torch.randn((1, v_size), dtype=torch.float32)

        # Warmup
        _ = scores.masked_fill(~precompiled.unsqueeze(0), float("-inf"))

        t0 = time.perf_counter()
        for _ in range(num_steps):
            _ = scores.masked_fill(~precompiled.unsqueeze(0), float("-inf"))
        precomp_us = ((time.perf_counter() - t0) / num_steps) * 1e6

        t1 = time.perf_counter()
        for _ in range(num_steps):
            mask_list = [bool(pattern.match(tok)) for tok in synth_vocab]
            dyn_mask = torch.tensor(mask_list, dtype=torch.bool).unsqueeze(0)
            _ = scores.masked_fill(~dyn_mask, float("-inf"))
        regex_us = ((time.perf_counter() - t1) / num_steps) * 1e6

        points.append(
            MaskingLatencyPoint(
                vocab_size=v_size,
                precompiled_us_per_step=round(precomp_us, 2),
                naive_regex_us_per_step=round(regex_us, 2),
                speedup_x=round(regex_us / max(precomp_us, 1e-3), 2),
            )
        )
    return points


def run_constrained_decoding_lab(
    config: ConstrainedDecodingLabConfig | None = None,
) -> tuple[ConstrainedDecodingLabReport, dict[str, Any]]:
    """Run the complete deterministic offline Station 08 FSM Constrained Decoding lab."""
    cfg = config or ConstrainedDecodingLabConfig()
    set_deterministic_seed(cfg.seed)

    tokenizer, vocab, id_to_tok = build_schema_tokenizer()
    model = build_compact_qwen2_model(cfg, vocab)
    fsm = EnterpriseJSONSchemaFSM(vocab)

    prompts = [
        "<bos> تصنيف تذكرة استرجاع عربي",
        "<bos> classify ticket rag english",
        "<bos> ملخص تذكرة عربي",
        "<bos> summarize ticket english",
        "<bos> ner ticket arabic",
    ]
    eos_id = vocab["<eos>"]
    pad_id = vocab["<pad>"]
    max_new_tokens = fsm.num_states  # exact length for schema + <eos>

    unconstrained_greedy_ok = 0
    unconstrained_min_p_ok = 0
    fsm_greedy_ok = 0
    fsm_min_p_ok = 0
    sample_unconstrained = ""
    sample_fsm_json = ""
    sample_fsm_parsed: EnterpriseTicketExtraction | None = None

    for run_idx in range(cfg.num_eval_runs):
        prompt_text = prompts[run_idx % len(prompts)]
        p_ids = torch.tensor([tokenizer.encode(prompt_text).ids], dtype=torch.long)
        prompt_len = int(p_ids.shape[1])

        # 1. Unconstrained Greedy
        ug_ids = generate_with_qwen2(
            model, p_ids, eos_id, pad_id, max_new_tokens=max_new_tokens, do_sample=False, seed=cfg.seed + run_idx
        )
        ug_txt = decode_tokens_to_text(ug_ids, id_to_tok, eos_id)
        if run_idx == 0:
            sample_unconstrained = ug_txt
        if validate_structured_json(ug_txt)[0]:
            unconstrained_greedy_ok += 1

        # 2. Unconstrained Min-p Sampling
        um_proc = LogitsProcessorList([MinPLogitsProcessor(min_p=cfg.min_p, temperature=cfg.temperature)])
        um_ids = generate_with_qwen2(
            model,
            p_ids,
            eos_id,
            pad_id,
            max_new_tokens=max_new_tokens,
            logits_processor=um_proc,
            do_sample=True,
            seed=cfg.seed + 100 + run_idx,
        )
        if validate_structured_json(decode_tokens_to_text(um_ids, id_to_tok, eos_id))[0]:
            unconstrained_min_p_ok += 1

        # 3. FSM-Constrained Greedy
        fg_proc = LogitsProcessorList([FSMConstrainedLogitsProcessor(fsm=fsm, prompt_length=prompt_len)])
        fg_ids = generate_with_qwen2(
            model,
            p_ids,
            eos_id,
            pad_id,
            max_new_tokens=max_new_tokens,
            logits_processor=fg_proc,
            do_sample=False,
            seed=cfg.seed + 200 + run_idx,
        )
        fg_txt = decode_tokens_to_text(fg_ids, id_to_tok, eos_id)
        ok_fg, parsed_fg, _ = validate_structured_json(fg_txt)
        if ok_fg:
            fsm_greedy_ok += 1
            if sample_fsm_parsed is None and parsed_fg is not None:
                sample_fsm_json = fg_txt
                sample_fsm_parsed = parsed_fg

        # 4. FSM-Constrained + Min-p Sampling (composed transformers.LogitsProcessorList)
        fm_proc = LogitsProcessorList(
            [
                FSMConstrainedLogitsProcessor(fsm=fsm, prompt_length=prompt_len),
                MinPLogitsProcessor(min_p=cfg.min_p, temperature=cfg.temperature),
            ]
        )
        fm_ids = generate_with_qwen2(
            model,
            p_ids,
            eos_id,
            pad_id,
            max_new_tokens=max_new_tokens,
            logits_processor=fm_proc,
            do_sample=True,
            seed=cfg.seed + 300 + run_idx,
        )
        fm_txt = decode_tokens_to_text(fm_ids, id_to_tok, eos_id)
        if validate_structured_json(fm_txt)[0]:
            fsm_min_p_ok += 1

    assert sample_fsm_parsed is not None, "FSM constrained generation must always produce valid Pydantic output."

    first_prompt = torch.tensor([tokenizer.encode(prompts[0]).ids], dtype=torch.long)
    kv_diff = audit_kv_cache_parity_with_fsm(model, first_prompt, fsm, steps=6)
    prob_audit = audit_probability_redistribution(model, first_prompt, fsm, vocab)
    latency_curve = benchmark_mask_cache_vs_regex_scan(fsm, id_to_tok)

    report = ConstrainedDecodingLabReport(
        vocab_size=len(vocab),
        num_fsm_states=fsm.num_states,
        num_eval_runs=cfg.num_eval_runs,
        unconstrained_greedy_valid_rate=round(unconstrained_greedy_ok / cfg.num_eval_runs, 4),
        unconstrained_min_p_valid_rate=round(unconstrained_min_p_ok / cfg.num_eval_runs, 4),
        fsm_greedy_valid_rate=round(fsm_greedy_ok / cfg.num_eval_runs, 4),
        fsm_min_p_valid_rate=round(fsm_min_p_ok / cfg.num_eval_runs, 4),
        sample_unconstrained_output=sample_unconstrained,
        sample_fsm_json_output=sample_fsm_json,
        sample_fsm_parsed=sample_fsm_parsed,
        kv_cache_parity_max_diff=kv_diff,
        disallowed_prob_mass_before_fsm=prob_audit["disallowed_before"],
        disallowed_prob_mass_after_fsm=prob_audit["disallowed_after"],
        allowed_prob_sum_after_fsm=prob_audit["allowed_sum_after"],
        latency_curve=latency_curve,
        max_vocab_speedup_x=max(pt.speedup_x for pt in latency_curve),
    )
    artifacts = {
        "prob_audit": prob_audit,
    }
    return report, artifacts


def plot_constrained_decoding_diagnostics(
    report: ConstrainedDecodingLabReport,
    artifacts: dict[str, Any],
    out_path: str | Path | None = None,
) -> matplotlib.figure.Figure:
    """Plot Unconstrained vs FSM validity rate + Bitmask vs Regex latency + Probability redistribution."""
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), dpi=130)
    fig.suptitle(
        "Station 08 Diagnostics: FSM LogitsProcessor Constrained Decoding (Qwen2 + KV-Cache + Pydantic v2)",
        fontsize=11.5,
        fontweight="bold",
    )

    # Panel 1: Schema Validity Rate (%)
    ax0 = axes[0]
    modes = ["Unconstrained\nGreedy", "Unconstrained\nMin-p", "FSM-Constrained\nGreedy", "FSM-Constrained\nMin-p"]
    rates = [
        report.unconstrained_greedy_valid_rate * 100.0,
        report.unconstrained_min_p_valid_rate * 100.0,
        report.fsm_greedy_valid_rate * 100.0,
        report.fsm_min_p_valid_rate * 100.0,
    ]
    colors = ["#dc2626", "#f97316", "#16a34a", "#2563eb"]
    bars = ax0.bar(modes, rates, color=colors, width=0.58)
    for bar, val in zip(bars, rates, strict=True):
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax0.set_ylim(0, 116)
    ax0.set_ylabel("Strict Pydantic v2 Valid Rate (%)")
    ax0.set_title(f"JSON + Schema Compliance\n(N={report.num_eval_runs} runs, extra='forbid')")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: Precompiled Bitmask Cache vs Naive Per-Step Regex Scan Latency
    ax1 = axes[1]
    v_sizes = [pt.vocab_size for pt in report.latency_curve]
    pre_us = [pt.precompiled_us_per_step for pt in report.latency_curve]
    reg_us = [pt.naive_regex_us_per_step for pt in report.latency_curve]
    ax1.plot(v_sizes, reg_us, marker="s", linewidth=2.2, color="#dc2626", label="Naive Per-Step Regex Scan")
    ax1.plot(v_sizes, pre_us, marker="o", linewidth=2.2, color="#16a34a", label="Precompiled State->Bitmask Cache")
    ax1.set_xlabel("Vocabulary Size (|V|)")
    ax1.set_ylabel("Masking Overhead (us / decode step)")
    ax1.set_title(f"Masking Overhead vs |V|\n(Max Speedup: {report.max_vocab_speedup_x:.1f}x)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 3: Probability Mass Redistribution at FSM State VAL_INTENT
    ax2 = axes[2]
    pa = artifacts["prob_audit"]
    # Keep ASCII labels for matplotlib glyph clarity
    disp_labels = [t.replace("مرحباً", "AR_filler") for t in pa["tracked_tokens"]]
    x = np.arange(len(disp_labels))
    w = 0.36
    ax2.bar(x - w / 2, pa["tracked_raw"], width=w, color="#94a3b8", label="Raw Unconstrained p(v)")
    ax2.bar(x + w / 2, pa["tracked_masked"], width=w, color="#2563eb", label="FSM-Masked p_FSM(v|s)")
    ax2.axvline(len(INTENT_VALUE_TOKENS) - 0.5, color="#dc2626", linestyle="--", linewidth=1.3)
    ax2.text(
        len(INTENT_VALUE_TOKENS) - 0.35,
        max(pa["tracked_masked"]) * 0.92,
        "Blocked (-inf)\nDisallowed=0.0",
        color="#b91c1c",
        fontsize=7.5,
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(disp_labels, rotation=32, ha="right", fontsize=7.5)
    ax2.set_ylabel("Token Probability")
    ax2.set_title("Logit Masking Redistribution\n(Allowed Enum vs Blocked Distractors)")
    ax2.legend(loc="upper right", fontsize=7.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Station 08 Offline FSM Constrained Decoding Lab.")
    parser.add_argument("--out", type=str, default=None, help="Optional PNG output path for diagnostic plots.")
    args = parser.parse_args()

    report, artifacts = run_constrained_decoding_lab()
    print(f"Schema Vocab / FSM States           : |V|={report.vocab_size}, states={report.num_fsm_states}")
    print(
        f"Unconstrained Validity (Greedy/MinP): {report.unconstrained_greedy_valid_rate:.0%} / "
        f"{report.unconstrained_min_p_valid_rate:.0%}"
    )
    print(
        f"FSM-Constrained Valid  (Greedy/MinP): {report.fsm_greedy_valid_rate:.0%} / "
        f"{report.fsm_min_p_valid_rate:.0%}"
    )
    print(f"Sample Unconstrained Output         : {report.sample_unconstrained_output[:90]}")
    print(f"Sample FSM Valid JSON               : {report.sample_fsm_json_output}")
    print(f"KV-Cache + FSM Parity Max Diff      : {report.kv_cache_parity_max_diff}")
    print(
        f"Disallowed Prob Mass (Before->After): {report.disallowed_prob_mass_before_fsm:.4f} -> "
        f"{report.disallowed_prob_mass_after_fsm:.6f} (Allowed sum={report.allowed_prob_sum_after_fsm:.6f})"
    )
    print(f"Precompiled Bitmask Max Speedup     : {report.max_vocab_speedup_x:.1f}x vs naive regex scan")

    if args.out:
        matplotlib.use("Agg")
        fig = plot_constrained_decoding_diagnostics(report, artifacts, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic plot to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
