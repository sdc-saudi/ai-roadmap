"""Stage 2: Offline Qwen2ForCausalLM + FSMConstrainedLogitsProcessor + Min-p + KV-Cache, BPB & Arabic chrF++."""

from __future__ import annotations

import json
import math
from typing import Literal

import sacrebleu
import torch
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import LogitsProcessor, LogitsProcessorList, Qwen2Config, Qwen2ForCausalLM

torch.set_num_threads(1)

JSON_PUNCT = ["{", "}", ":", ","]
FIELD_KEYS = ['"doc_id"', '"primary_org"', '"location"', '"confidence"', '"grounded"']
DOC_ID_VALUES = ['"DOC-01"', '"DOC-02"', '"DOC-06"', '"DOC-07"']
ORG_VALUES = ['"أرامكو_السعودية"', '"سدايا"', '"SDAIA"', '"Saudi_Aramco"']
LOC_VALUES = ['"الرياض"', '"جدة"', '"Riyadh"', '"Dhahran"']
CONF_VALUES = ["0.84", "0.91", "0.95", "0.98"]
BOOL_VALUES = ["true", "false"]
PROMPT_AND_DISTRACTORS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "```json",
    "```",
    "Sure",
    "مرحباً",
    "تقرير",
    "موثق",
    "extract",
    "entities",
    "grounded",
    "arabic",
    "english",
    '"HALLUCINATED_DOC"',
    '"UNKNOWN_ORG"',
    "1.75",
    "extra_field",
]

# Arabic reference vs faithful morphological candidate summaries for sacrebleu chrF++ evaluation
ARABIC_EVAL_REFERENCES: list[str] = [
    "أطلقت أرامكو السعودية مشروعاً للذكاء الاصطناعي في الرياض وفق التقرير الموثّق.",
    "أعلنت سدايا معايير حوكمة البيانات في جدة والرياض ضمن المبادرة الوطنية.",
    "قاد خالد العتيبي فريق الأبحاث اللغوية في جامعة الملك سعود بدقة عالية.",
]
ARABIC_EVAL_HYPOTHESES: list[str] = [
    "أطلقت أرامكو السعودية مشروعاً للذكاء الاصطناعي بالرياض وفق التقرير الموثق.",
    "أعلنت سدايا معايير حوكمة البيانات بجدة والرياض ضمن المبادرة الوطنية.",
    "قاد خالد العتيبي فريق الأبحاث اللغوية بجامعة الملك سعود بدقة عالية.",
]


class GroundedEntityReport(BaseModel):
    """Strict Pydantic v2 (extra='forbid') contract enforced at decode time by FSMConstrainedLogitsProcessor."""

    model_config = ConfigDict(extra="forbid")

    doc_id: Literal["DOC-01", "DOC-02", "DOC-06", "DOC-07"]
    primary_org: Literal["أرامكو_السعودية", "سدايا", "SDAIA", "Saudi_Aramco"]
    location: Literal["الرياض", "جدة", "Riyadh", "Dhahran"]
    confidence: float = Field(ge=0.0, le=1.0)
    grounded: bool


class ConstrainedGenResult(BaseModel):
    """Structured Stage 2 summary for Qwen2 FSM decoding, KV-Cache parity, BPB, and Arabic chrF++."""

    model_config = ConfigDict(extra="forbid")

    vocab_size: int
    num_runs: int
    unconstrained_valid_rate: float
    fsm_constrained_valid_rate: float
    kv_cache_max_abs_diff: float
    sample_json_output: str
    sample_parsed_report: GroundedEntityReport
    tokenizer_fair_bpb: float
    arabic_chrf_pp: float
    arabic_bleu: float


def build_report_tokenizer() -> tuple[Tokenizer, dict[str, int], dict[int, str]]:
    """Create local Rust WordLevel tokenizer covering strict JSON grammar + Arabic/EN entities + distractors."""
    ordered = (
        PROMPT_AND_DISTRACTORS
        + JSON_PUNCT
        + FIELD_KEYS
        + DOC_ID_VALUES
        + ORG_VALUES
        + LOC_VALUES
        + CONF_VALUES
        + BOOL_VALUES
    )
    vocab: dict[str, int] = {}
    for tok in ordered:
        if tok not in vocab:
            vocab[tok] = len(vocab)
    id_to_tok = {idx: tok for tok, idx in vocab.items()}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return tokenizer, vocab, id_to_tok


def build_compact_qwen2(vocab: dict[str, int], seed: int = 42) -> Qwen2ForCausalLM:
    """Instantiate compact offline Qwen2ForCausalLM from explicit Qwen2Config (zero network calls)."""
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=48,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=96,
        bos_token_id=vocab["<bos>"],
        eos_token_id=vocab["<eos>"],
        pad_token_id=vocab["<pad>"],
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


class FSMConstrainedLogitsProcessor(LogitsProcessor):
    """Precompiled state-to-bitmask FSM LogitsProcessor guaranteeing 100% Pydantic v2 JSON validity."""

    def __init__(self, prompt_len: int, vocab: dict[str, int]) -> None:
        self.prompt_len = prompt_len
        self.vocab_size = len(vocab)
        # Deterministic 22-token JSON template:
        # { "doc_id" : VAL , "primary_org" : VAL , "location" : VAL , "confidence" : VAL , "grounded" : VAL } <eos>
        step_allowed_tokens: list[list[str]] = [
            ["{"],
            ['"doc_id"'],
            [":"],
            DOC_ID_VALUES,
            [","],
            ['"primary_org"'],
            [":"],
            ORG_VALUES,
            [","],
            ['"location"'],
            [":"],
            LOC_VALUES,
            [","],
            ['"confidence"'],
            [":"],
            CONF_VALUES,
            [","],
            ['"grounded"'],
            [":"],
            BOOL_VALUES,
            ["}"],
            ["<eos>"],
        ]
        self.num_states = len(step_allowed_tokens)
        self.state_bitmasks = torch.zeros((self.num_states, self.vocab_size), dtype=torch.bool)
        for state_idx, allowed in enumerate(step_allowed_tokens):
            for tok in allowed:
                self.state_bitmasks[state_idx, vocab[tok]] = True

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        step = int(input_ids.shape[1] - self.prompt_len)
        state = min(max(step, 0), self.num_states - 1)
        mask = self.state_bitmasks[state].to(scores.device)
        return scores.masked_fill(~mask.unsqueeze(0), float("-inf"))


class MinPLogitsProcessor(LogitsProcessor):
    """Min-p truncation processor: retains tokens with p >= min_p * p_max while preserving at least top-1."""

    def __init__(self, min_p: float = 0.08, temperature: float = 0.85) -> None:
        self.min_p = min_p
        self.temperature = temperature

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scaled = scores / self.temperature
        probs = torch.softmax(scaled, dim=-1)
        max_prob, _ = probs.max(dim=-1, keepdim=True)
        keep = probs >= (self.min_p * max_prob)
        top_idx = torch.argmax(scaled, dim=-1, keepdim=True)
        keep.scatter_(1, top_idx, True)
        return scaled.masked_fill(~keep, float("-inf"))


def decode_tokens_to_text(token_ids: list[int], id_to_tok: dict[int, str]) -> str:
    tokens = [id_to_tok[tid] for tid in token_ids if id_to_tok.get(tid) not in ("<eos>", "<pad>", "<bos>")]
    return " ".join(tokens)


def compute_bits_per_byte(
    model: Qwen2ForCausalLM,
    token_ids: list[int],
    raw_text: str,
) -> float:
    """Compute exact tokenizer-fair Bits-Per-Byte (BPB) = total_nats / (utf8_bytes * ln 2)."""
    utf8_bytes = max(len(raw_text.encode("utf-8")), 1)
    inp = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=inp).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = inp[:, 1:].contiguous()
        loss_fn = torch.nn.CrossEntropyLoss(reduction="sum")
        total_nats = float(loss_fn(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1)).item())
    return float(total_nats / (utf8_bytes * math.log(2.0)))


def compute_arabic_chrf_pp(
    hypotheses: list[str],
    references: list[str],
) -> tuple[float, float]:
    """Compute corpus-level Arabic chrF++ (word_order=2) and BLEU via sacrebleu."""
    chrf_pp = float(sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score)
    bleu = float(sacrebleu.corpus_bleu(hypotheses, [references]).score)
    return chrf_pp, bleu


def verify_kv_cache_parity(model: Qwen2ForCausalLM, prompt_ids: torch.Tensor) -> float:
    """Compare step-by-step KV-Cache (use_cache=True) logits against full recomputation (use_cache=False)."""
    with torch.no_grad():
        out_full = model(input_ids=prompt_ids, use_cache=False).logits
        past = None
        step_logits: list[torch.Tensor] = []
        for pos in range(prompt_ids.shape[1]):
            tok = prompt_ids[:, pos : pos + 1]
            out_step = model(input_ids=tok, past_key_values=past, use_cache=True)
            past = out_step.past_key_values
            step_logits.append(out_step.logits)
        cat_cached = torch.cat(step_logits, dim=1)
        return float((out_full - cat_cached).abs().max().item())


def run_constrained_generation_stage(
    seed: int = 42,
    num_runs: int = 6,
) -> tuple[ConstrainedGenResult, Qwen2ForCausalLM, dict[str, int], torch.Tensor]:
    """Execute Qwen2 FSM-constrained + Min-p + KV-Cache generation, BPB, and Arabic chrF++ audit."""
    _, vocab, id_to_tok = build_report_tokenizer()
    model = build_compact_qwen2(vocab, seed=seed)

    prompt_tokens = ["<bos>", "تقرير", "موثق", "extract", "entities", "grounded"]
    prompt_ids = torch.tensor([[vocab[t] for t in prompt_tokens]], dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)
    prompt_len = int(prompt_ids.shape[1])

    kv_diff = verify_kv_cache_parity(model, prompt_ids)

    unconstrained_valid = 0
    fsm_valid = 0
    sample_json = ""
    sample_parsed: GroundedEntityReport | None = None
    sample_full_ids: list[int] = []

    for run_idx in range(num_runs):
        torch.manual_seed(seed + run_idx)
        # Unconstrained generation with Min-p + KV-Cache
        unc_out = model.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            max_new_tokens=22,
            do_sample=True,
            use_cache=True,
            pad_token_id=vocab["<pad>"],
            eos_token_id=vocab["<eos>"],
            logits_processor=LogitsProcessorList([MinPLogitsProcessor(min_p=0.08, temperature=0.85)]),
        )
        unc_text = decode_tokens_to_text(unc_out[0, prompt_len:].tolist(), id_to_tok)
        try:
            GroundedEntityReport.model_validate(json.loads(unc_text))
            unconstrained_valid += 1
        except Exception:
            pass

        # FSM-constrained + Min-p + KV-Cache generation
        torch.manual_seed(seed + 100 + run_idx)
        fsm_proc = FSMConstrainedLogitsProcessor(prompt_len=prompt_len, vocab=vocab)
        fsm_out = model.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            max_new_tokens=fsm_proc.num_states,
            do_sample=True,
            use_cache=True,
            pad_token_id=vocab["<pad>"],
            eos_token_id=vocab["<eos>"],
            logits_processor=LogitsProcessorList([fsm_proc, MinPLogitsProcessor(min_p=0.08, temperature=0.85)]),
        )
        gen_ids = fsm_out[0, prompt_len:].tolist()
        fsm_text = decode_tokens_to_text(gen_ids, id_to_tok)
        parsed = GroundedEntityReport.model_validate(json.loads(fsm_text))
        fsm_valid += 1
        if run_idx == 0:
            sample_json = fsm_text
            sample_parsed = parsed
            sample_full_ids = fsm_out[0].tolist()

    assert sample_parsed is not None
    bpb = compute_bits_per_byte(model, sample_full_ids, sample_json)
    chrf_pp, bleu = compute_arabic_chrf_pp(ARABIC_EVAL_HYPOTHESES, ARABIC_EVAL_REFERENCES)

    result = ConstrainedGenResult(
        vocab_size=len(vocab),
        num_runs=num_runs,
        unconstrained_valid_rate=round(unconstrained_valid / num_runs, 4),
        fsm_constrained_valid_rate=round(fsm_valid / num_runs, 4),
        kv_cache_max_abs_diff=round(kv_diff, 8),
        sample_json_output=sample_json,
        sample_parsed_report=sample_parsed,
        tokenizer_fair_bpb=round(bpb, 4),
        arabic_chrf_pp=round(chrf_pp, 4),
        arabic_bleu=round(bleu, 4),
    )
    return result, model, vocab, prompt_ids
