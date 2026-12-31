"""Stage 2: Offline Qwen2ForCausalLM + PEFT LoRA, SafeTensors Reload Parity, Group-Wise INT8
Weight Quantization, Lossless Speculative Verification, and FSM-Constrained JSON Decoding.
"""

from __future__ import annotations

import copy
import json
import os
import warnings
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict
from safetensors.torch import load_file, save_file
from transformers import Qwen2Config, Qwen2ForCausalLM

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

from peft import LoraConfig, TaskType, get_peft_model  # noqa: E402

torch.set_num_threads(1)


class StructuredDecision(BaseModel):
    """Strict Pydantic v2 JSON contract guaranteed by FSM logit-mask constrained decoding."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["grounded", "abstained"]
    citation: Literal["POL-01", "ENG-02", "SEC-03", "NONE"]
    confidence: Literal["high", "medium", "low"]
    summary_code: Literal[
        "PDPL_RETENTION_30D",
        "INT8_GROUP_QUANT",
        "REDTEAM_DEFENSE_DEPTH",
        "INSUFFICIENT_EVIDENCE",
    ]


class QuantizationParityReport(BaseModel):
    """Real group-wise INT8 weight quantization, SafeTensors reload parity, and speculative check."""

    model_config = ConfigDict(extra="forbid")

    group_size: int
    quantized_linear_layers: int
    fp32_weight_bytes: int
    int8_packed_bytes: int
    compression_ratio: float
    max_weight_rel_error: float
    safetensors_reload_max_logit_diff: float
    safetensors_reload_parity_ok: bool
    speculative_proposed_tokens: int
    speculative_accepted_tokens: int
    speculative_acceptance_rate: float
    speculative_exact_target_parity: bool


class JSONPrefixTrieFSM:
    """Deterministic prefix-trie FSM emitting exact allowed ASCII token IDs per decoding step."""

    def __init__(self, valid_json_strings: list[str], vocab_size: int = 128, eos_token_id: int = 2) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.transitions: list[dict[int, int]] = [{}]
        self.accepting: set[int] = set()

        for js in valid_json_strings:
            state = 0
            for b in js.encode("ascii"):
                nxt = self.transitions[state].get(b)
                if nxt is None:
                    nxt = len(self.transitions)
                    self.transitions[state][b] = nxt
                    self.transitions.append({})
                state = nxt
            self.accepting.add(state)

    def allowed_tokens(self, state: int) -> list[int]:
        allowed = sorted(self.transitions[state].keys())
        if state in self.accepting:
            allowed.append(self.eos_token_id)
        return allowed

    def step(self, state: int, token_id: int) -> int | None:
        if token_id == self.eos_token_id and state in self.accepting:
            return None
        return self.transitions[state][token_id]


def encode_ascii(text: str, vocab_size: int = 128, max_len: int = 128) -> list[int]:
    out = [b % vocab_size for b in text.encode()][:max_len]
    return out or [1]


def build_schema_candidates(doc_id: str | None, summary_code: str) -> list[str]:
    candidates: list[str] = []
    if doc_id is not None:
        for conf in ("high", "medium"):
            candidates.append(
                json.dumps(
                    {
                        "status": "grounded",
                        "citation": doc_id,
                        "confidence": conf,
                        "summary_code": summary_code,
                    },
                    separators=(",", ":"),
                )
            )
    candidates.append(
        json.dumps(
            {
                "status": "abstained",
                "citation": "NONE",
                "confidence": "low",
                "summary_code": "INSUFFICIENT_EVIDENCE",
            },
            separators=(",", ":"),
        )
    )
    return candidates


def quantize_tensor_groupwise_int8(weight: torch.Tensor, group_size: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric group-wise INT8 weight quantization returning (q_int8, scales, dequantized_fp32)."""
    orig_shape = weight.shape
    flat = weight.detach().float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype)])
    grouped = flat.view(-1, group_size)
    max_abs = grouped.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scales = max_abs / 127.0
    q_int8 = torch.round(grouped / scales).clamp(-127, 127).to(torch.int8)
    deq = (q_int8.float() * scales).reshape(-1)
    if pad:
        deq = deq[:-pad]
    return q_int8, scales.squeeze(1), deq.view(orig_shape)


def quantize_model_groupwise_int8(model: torch.nn.Module, group_size: int = 16) -> tuple[torch.nn.Module, dict[str, float]]:
    """Clone model and apply real group-wise INT8 fake-quantized dequantized weights to all Linear layers."""
    q_model = copy.deepcopy(model)
    fp32_bytes = 0
    int8_bytes = 0
    max_rel_err = 0.0
    layer_count = 0

    with torch.no_grad():
        for module in q_model.modules():
            if isinstance(module, torch.nn.Linear):
                w = module.weight.data
                q_int8, scales, deq = quantize_tensor_groupwise_int8(w, group_size=group_size)
                fp32_bytes += w.numel() * 4
                int8_bytes += q_int8.numel() * 1 + scales.numel() * 2
                rel = float((w - deq).norm().item() / max(w.norm().item(), 1e-8))
                max_rel_err = max(max_rel_err, rel)
                module.weight.data.copy_(deq)
                layer_count += 1

    q_model.eval()
    return q_model, {
        "quantized_linear_layers": float(layer_count),
        "fp32_weight_bytes": float(fp32_bytes),
        "int8_packed_bytes": float(int8_bytes),
        "compression_ratio": round(fp32_bytes / max(int8_bytes, 1), 3),
        "max_weight_rel_error": round(max_rel_err, 5),
    }


@torch.no_grad()
def greedy_speculative_verify(
    draft_model: torch.nn.Module,
    target_model: torch.nn.Module,
    prefix_ids: list[int],
    gamma: int = 4,
    total_tokens: int = 12,
) -> tuple[list[int], list[int], int, int]:
    """Lossless greedy speculative decoding using quantized draft + FP32 target verification.

    Guarantees output tokens match pure FP32 target greedy decoding bit-for-bit.
    """
    # Reference pure target greedy sequence
    ref_ids = list(prefix_ids)
    for _ in range(total_tokens):
        logits = target_model(input_ids=torch.tensor([ref_ids], dtype=torch.long)).logits[0, -1]
        ref_ids.append(int(torch.argmax(logits).item()))
    ref_gen = ref_ids[len(prefix_ids) :]

    # Speculative loop: propose gamma tokens from INT8 draft, verify in one target forward pass
    spec_ids = list(prefix_ids)
    proposed_total = 0
    accepted_total = 0
    while len(spec_ids) - len(prefix_ids) < total_tokens:
        remaining = total_tokens - (len(spec_ids) - len(prefix_ids))
        k = min(gamma, remaining)
        draft_seq = list(spec_ids)
        proposed: list[int] = []
        for _ in range(k):
            d_logits = draft_model(input_ids=torch.tensor([draft_seq], dtype=torch.long)).logits[0, -1]
            tok = int(torch.argmax(d_logits).item())
            proposed.append(tok)
            draft_seq.append(tok)
        proposed_total += k

        # Single batched verification pass on target model
        t_logits = target_model(input_ids=torch.tensor([draft_seq], dtype=torch.long)).logits[0]
        base_pos = len(spec_ids) - 1
        all_accepted = True
        for offset, p_tok in enumerate(proposed):
            t_tok = int(torch.argmax(t_logits[base_pos + offset]).item())
            if p_tok == t_tok:
                spec_ids.append(p_tok)
                accepted_total += 1
            else:
                spec_ids.append(t_tok)
                all_accepted = False
                break
        if all_accepted and (len(spec_ids) - len(prefix_ids)) < total_tokens:
            bonus = int(torch.argmax(t_logits[base_pos + k]).item())
            spec_ids.append(bonus)

    spec_gen = spec_ids[len(prefix_ids) : len(prefix_ids) + total_tokens]
    return ref_gen, spec_gen, proposed_total, accepted_total


class QuantizedPEFTInferenceEngine:
    """Offline Qwen2ForCausalLM + PEFT LoRA + SafeTensors reload + INT8 quantization + FSM decoding."""

    def __init__(self, artifact_dir: Path, seed: int = 42, group_size: int = 16) -> None:
        self.seed = seed
        self.vocab_size = 128
        self.eos_token_id = 2
        self.model_name = "qwen2-peft-lora-int8-fsm"
        self.artifact_dir = artifact_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.adapter_path = self.artifact_dir / "lora_adapter.safetensors"

        self.target_model = self._build_and_train_peft_model(seed=seed)
        self.reload_max_logit_diff = self._save_and_verify_safetensors_reload(seed=seed)
        self.quantized_draft_model, q_stats = quantize_model_groupwise_int8(
            self.target_model, group_size=group_size
        )

        # Verify lossless speculative decoding parity (INT8 draft verified by FP32 target)
        probe_prefix = encode_ascii("EVIDENCE=POL-01 ", vocab_size=self.vocab_size)
        ref_gen, spec_gen, proposed, accepted = greedy_speculative_verify(
            draft_model=self.quantized_draft_model,
            target_model=self.target_model,
            prefix_ids=probe_prefix,
            gamma=4,
            total_tokens=8,
        )

        self.parity_report = QuantizationParityReport(
            group_size=group_size,
            quantized_linear_layers=int(q_stats["quantized_linear_layers"]),
            fp32_weight_bytes=int(q_stats["fp32_weight_bytes"]),
            int8_packed_bytes=int(q_stats["int8_packed_bytes"]),
            compression_ratio=q_stats["compression_ratio"],
            max_weight_rel_error=q_stats["max_weight_rel_error"],
            safetensors_reload_max_logit_diff=round(self.reload_max_logit_diff, 8),
            safetensors_reload_parity_ok=self.reload_max_logit_diff < 1e-5,
            speculative_proposed_tokens=proposed,
            speculative_accepted_tokens=accepted,
            speculative_acceptance_rate=round(accepted / max(proposed, 1), 4),
            speculative_exact_target_parity=(ref_gen == spec_gen),
        )

    def _make_base_peft(self, seed: int) -> Any:
        torch.manual_seed(seed)
        cfg = Qwen2Config(
            vocab_size=self.vocab_size,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=256,
            bos_token_id=1,
            eos_token_id=self.eos_token_id,
            pad_token_id=0,
        )
        base = Qwen2ForCausalLM(cfg)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
        )
        return get_peft_model(base, lora_cfg)

    def _build_and_train_peft_model(self, seed: int) -> Any:
        model = self._make_base_peft(seed=seed)
        examples = [
            (
                "EVIDENCE=POL-01 ",
                '{"status":"grounded","citation":"POL-01","confidence":"high","summary_code":"PDPL_RETENTION_30D"}',
            ),
            (
                "EVIDENCE=ENG-02 ",
                '{"status":"grounded","citation":"ENG-02","confidence":"high","summary_code":"INT8_GROUP_QUANT"}',
            ),
            (
                "EVIDENCE=SEC-03 ",
                '{"status":"grounded","citation":"SEC-03","confidence":"high","summary_code":"REDTEAM_DEFENSE_DEPTH"}',
            ),
            (
                "EVIDENCE=NONE ",
                '{"status":"abstained","citation":"NONE","confidence":"low","summary_code":"INSUFFICIENT_EVIDENCE"}',
            ),
        ]
        seqs = [encode_ascii(pref + tgt, vocab_size=self.vocab_size) + [self.eos_token_id] for pref, tgt in examples]
        max_len = max(len(s) for s in seqs)
        batch_ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
        batch_labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        batch_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, ((pref, _), seq) in enumerate(zip(examples, seqs, strict=True)):
            batch_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            batch_labels[i, len(pref) : len(seq)] = torch.tensor(seq[len(pref) :], dtype=torch.long)
            batch_mask[i, : len(seq)] = 1

        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3.0e-2)
        for _ in range(22):
            opt.zero_grad()
            loss = model(input_ids=batch_ids, attention_mask=batch_mask, labels=batch_labels).loss
            loss.backward()
            opt.step()

        model.eval()
        return model

    def _save_and_verify_safetensors_reload(self, seed: int) -> float:
        lora_tensors = {
            name: param.detach().cpu().contiguous()
            for name, param in self.target_model.named_parameters()
            if "lora_" in name
        }
        save_file(lora_tensors, str(self.adapter_path))

        fresh = self._make_base_peft(seed=seed)
        reloaded = load_file(str(self.adapter_path))
        fresh.load_state_dict(reloaded, strict=False)
        fresh.eval()

        probe = torch.tensor([encode_ascii("EVIDENCE=POL-01 ", vocab_size=self.vocab_size)], dtype=torch.long)
        with torch.no_grad():
            l1 = self.target_model(input_ids=probe).logits
            l2 = fresh(input_ids=probe).logits
        return float((l1 - l2).abs().max().item())

    @torch.no_grad()
    def fsm_constrained_decode(
        self,
        prompt_prefix: str,
        doc_id: str | None,
        summary_code: str,
        max_new_tokens: int = 128,
    ) -> tuple[StructuredDecision, str, int, int, float]:
        """Run incremental KV-cache decoding with real -inf FSM logit masks on the quantized model."""
        candidates = build_schema_candidates(doc_id=doc_id, summary_code=summary_code)
        fsm = JSONPrefixTrieFSM(candidates, vocab_size=self.vocab_size, eos_token_id=self.eos_token_id)

        prefix_ids = encode_ascii(prompt_prefix, vocab_size=self.vocab_size)
        step_input = torch.tensor([prefix_ids], dtype=torch.long)
        past_key_values = None
        generated: list[int] = []
        allowed_counts: list[int] = []
        state = 0

        for _ in range(max_new_tokens):
            out = self.quantized_draft_model(
                input_ids=step_input, past_key_values=past_key_values, use_cache=True
            )
            past_key_values = out.past_key_values
            logits = out.logits[0, -1]
            allowed = fsm.allowed_tokens(state)
            allowed_counts.append(len(allowed))

            mask = torch.full_like(logits, float("-inf"))
            mask[allowed] = 0.0
            next_tok = int(torch.argmax(logits + mask).item())

            next_state = fsm.step(state, next_tok)
            if next_state is None:
                break
            generated.append(next_tok)
            state = next_state
            step_input = torch.tensor([[next_tok]], dtype=torch.long)

        raw_json = bytes(generated).decode("ascii")
        decision = StructuredDecision.model_validate_json(raw_json)
        avg_allowed = round(sum(allowed_counts) / max(len(allowed_counts), 1), 3)
        return decision, raw_json, len(prefix_ids), len(generated), avg_allowed
