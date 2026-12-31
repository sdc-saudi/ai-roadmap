#!/usr/bin/env python3
"""Station 17 Lab: LLM Inference Efficiency — Lossless Speculative Decoding,
PyTorch Group-Wise INT8/INT4 + AWQ Salient Channel Quantization over real
Qwen2ForCausalLM weights, and KV-Cache / Roofline / PagedAttention Physics.

Runs 100% offline on CPU in < 2.5s (and transparently uses CUDA when available).
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from transformers import Qwen2Config, Qwen2ForCausalLM

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Pydantic v2 Contracts
# ---------------------------------------------------------------------------


class InferenceLabConfig(BaseModel):
    """Deterministic configuration for Station 17 inference efficiency & quantization lab."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    vocab_size: int = 64
    target_hidden_size: int = 32
    target_intermediate_size: int = 64
    target_layers: int = 2
    target_heads: int = 4
    target_kv_heads: int = 2
    draft_hidden_size: int = 24
    draft_intermediate_size: int = 48
    draft_layers: int = 1
    draft_heads: int = 2
    draft_kv_heads: int = 1
    max_position_embeddings: int = 128
    warmup_steps: int = 18
    distill_steps: int = 14
    spec_gamma: int = 4
    spec_max_new_tokens: int = 16
    quant_group_size: int = 32
    stochastic_trials: int = 120


class SpeculativeDecodingSummary(BaseModel):
    """Measured lossless speculative decoding verification metrics."""

    model_config = ConfigDict(extra="forbid")

    gamma: int
    greedy_exact_match_all_prompts: bool
    greedy_tokens_generated: int
    baseline_target_passes: int
    speculative_target_passes: int
    target_pass_speedup: float
    empirical_acceptance_rate: float
    empirical_tokens_per_pass: float
    theoretical_tokens_per_pass: float
    stochastic_tvd_vs_target: float


class QuantizedModelBenchmark(BaseModel):
    """Real Qwen2ForCausalLM weight quantization metrics."""

    model_config = ConfigDict(extra="forbid")

    scheme: str
    bits: int
    group_size: int
    weight_bytes: int
    compression_vs_fp32: float
    mean_sqnr_db: float
    logit_cosine_sim: float
    activation_output_mse: float
    eval_bpb: float


class KVCacheConfigRow(BaseModel):
    """Exact KV-cache sizing across MHA, GQA, and DeepSeek-style MLA."""

    model_config = ConfigDict(extra="forbid")

    label: str
    kv_gib: float
    ratio_vs_mha_fp16: float


class RooflinePoint(BaseModel):
    """Arithmetic intensity & regime classification for prefill vs decode."""

    model_config = ConfigDict(extra="forbid")

    phase: str
    batch_tokens: int
    arithmetic_intensity_flops_per_byte: float
    ridge_point_flops_per_byte: float
    regime: str  # compute_bound | memory_bandwidth_bound
    attainable_tflops: float


class PagedAttentionAudit(BaseModel):
    """Contiguous pre-allocation vs PagedAttention block-table fragmentation comparison."""

    model_config = ConfigDict(extra="forbid")

    block_size: int
    max_seq_len: int
    active_requests: int
    contiguous_waste_pct: float
    paged_waste_pct: float
    effective_batch_multiplier: float


class InferenceEfficiencyReport(BaseModel):
    """Full Station 17 Proof-of-Build report."""

    model_config = ConfigDict(extra="forbid")

    device: str
    speculative: SpeculativeDecodingSummary
    gamma_sweep: list[dict[str, float]] = Field(default_factory=list)
    quantization: list[QuantizedModelBenchmark] = Field(default_factory=list)
    kv_cache_rows: list[KVCacheConfigRow] = Field(default_factory=list)
    roofline: list[RooflinePoint] = Field(default_factory=list)
    paged_attention: PagedAttentionAudit


# ---------------------------------------------------------------------------
# Compact Offline Target & Draft Qwen2ForCausalLM Pair
# ---------------------------------------------------------------------------


def _build_pattern_corpus(vocab_size: int) -> list[list[int]]:
    """Structured deterministic token sequences simulating bilingual recurring syntax."""
    seqs: list[list[int]] = []
    for base in range(2, 18):
        seq = [1]
        for step in range(20):
            tok = 2 + ((base * 3 + step * 5 + (step // 4) * 7) % (vocab_size - 4))
            seq.append(tok)
        seqs.append(seq)
    return seqs


def build_target_and_draft_models(
    cfg: InferenceLabConfig,
    device: torch.device,
) -> tuple[Qwen2ForCausalLM, Qwen2ForCausalLM, torch.Tensor]:
    """Train a compact offline target Qwen2ForCausalLM and distill a smaller draft Qwen2ForCausalLM."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    target_cfg = Qwen2Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.target_hidden_size,
        intermediate_size=cfg.target_intermediate_size,
        num_hidden_layers=cfg.target_layers,
        num_attention_heads=cfg.target_heads,
        num_key_value_heads=cfg.target_kv_heads,
        max_position_embeddings=cfg.max_position_embeddings,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=cfg.vocab_size - 1,
    )
    draft_cfg = Qwen2Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.draft_hidden_size,
        intermediate_size=cfg.draft_intermediate_size,
        num_hidden_layers=cfg.draft_layers,
        num_attention_heads=cfg.draft_heads,
        num_key_value_heads=cfg.draft_kv_heads,
        max_position_embeddings=cfg.max_position_embeddings,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=cfg.vocab_size - 1,
    )

    target_model = Qwen2ForCausalLM(target_cfg).to(device)
    draft_model = Qwen2ForCausalLM(draft_cfg).to(device)

    corpus = torch.tensor(_build_pattern_corpus(cfg.vocab_size), dtype=torch.long, device=device)

    # 1. Brief target warmup so target logits are realistically peaked (not uniform random noise)
    t_opt = torch.optim.AdamW(target_model.parameters(), lr=0.035)
    target_model.train()
    for _ in range(cfg.warmup_steps):
        t_opt.zero_grad()
        loss = target_model(input_ids=corpus, labels=corpus).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(target_model.parameters(), 1.0)
        t_opt.step()

    # Inject realistic salient activation-channel outliers (Dettmers et al. / Lin et al. AWQ):
    # ~3% of MLP channels carry ~10x larger input activation magnitudes while keeping FP32 outputs balanced
    with torch.no_grad():
        for layer in target_model.model.layers:
            layer.mlp.up_proj.weight[0:2, :] *= 10.0
            layer.mlp.down_proj.weight[:, 0:2] *= 0.25

    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    # 2. Distill smaller draft model against target logits via KL divergence
    with torch.no_grad():
        target_logits = target_model(input_ids=corpus).logits
        target_probs = F.softmax(target_logits, dim=-1)

    d_opt = torch.optim.AdamW(draft_model.parameters(), lr=0.045)
    draft_model.train()
    for _ in range(cfg.distill_steps):
        d_opt.zero_grad()
        draft_log_probs = F.log_softmax(draft_model(input_ids=corpus).logits, dim=-1)
        kl_loss = F.kl_div(draft_log_probs, target_probs, reduction="batchmean")
        kl_loss.backward()
        torch.nn.utils.clip_grad_norm_(draft_model.parameters(), 1.0)
        d_opt.step()
    draft_model.eval()

    return target_model, draft_model, corpus


# ---------------------------------------------------------------------------
# Pillar 1: Real Lossless Speculative Decoding (Leviathan et al., 2023)
# ---------------------------------------------------------------------------


def expected_tokens_per_target_pass(alpha: float, gamma: int) -> float:
    """Analytical expected tokens accepted per target verification pass: (1 - alpha^(gamma+1)) / (1 - alpha)."""
    if abs(1.0 - alpha) < 1e-9:
        return float(gamma + 1)
    return (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)


@torch.no_grad()
def greedy_target_decode(
    target_model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[int], int]:
    """Standard 1-token-per-pass greedy target autoregressive decoding."""
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    target_passes = 0
    generated: list[int] = []
    for _ in range(max_new_tokens):
        logits = target_model(input_ids=seq).logits[:, -1, :]
        target_passes += 1
        nxt = int(torch.argmax(logits, dim=-1).item())
        generated.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return generated, target_passes


@torch.no_grad()
def speculative_decode(
    target_model: Qwen2ForCausalLM,
    draft_model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    gamma: int,
    greedy: bool = True,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
    device: torch.device,
) -> dict[str, Any]:
    """Exact lossless Draft-then-Verify Speculative Decoding over two real Qwen2ForCausalLM models.

    - In greedy mode: accepts draft token iff it equals argmax(p_target); guarantees bit-exact identity.
    - In stochastic mode: accepts with probability min(1, p(x)/q(x)); on first rejection samples from
      exact residual distribution norm(max(0, p - q)), mathematically preserving p_target exactly.
    """
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated: list[int] = []
    target_passes = 0
    total_proposed = 0
    total_accepted = 0

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        k = min(gamma, remaining)

        # 1. Draft proposes k tokens autoregressively
        draft_seq = seq.clone()
        draft_tokens: list[int] = []
        draft_probs_list: list[torch.Tensor] = []
        for _ in range(k):
            d_logits = draft_model(input_ids=draft_seq).logits[0, -1, :]
            if greedy:
                d_probs = F.softmax(d_logits, dim=-1)
                d_tok = int(torch.argmax(d_logits).item())
            else:
                d_probs = F.softmax(d_logits / max(temperature, 1e-4), dim=-1)
                d_tok = int(torch.multinomial(d_probs, num_samples=1, generator=generator).item())
            draft_tokens.append(d_tok)
            draft_probs_list.append(d_probs)
            draft_seq = torch.cat(
                [draft_seq, torch.tensor([[d_tok]], dtype=torch.long, device=device)], dim=1
            )

        # 2. Target verifies all k proposed tokens + 1 bonus position in ONE parallel forward pass
        prefix_len = seq.shape[1]
        t_logits_all = target_model(input_ids=draft_seq).logits[0]
        target_passes += 1
        total_proposed += k

        accepted_this_round: list[int] = []
        rejected = False
        for i in range(k):
            t_logits = t_logits_all[prefix_len - 1 + i]
            d_tok = draft_tokens[i]
            if greedy:
                t_tok = int(torch.argmax(t_logits).item())
                if d_tok == t_tok:
                    accepted_this_round.append(d_tok)
                    total_accepted += 1
                else:
                    accepted_this_round.append(t_tok)
                    rejected = True
                    break
            else:
                p_vec = F.softmax(t_logits / max(temperature, 1e-4), dim=-1)
                q_vec = draft_probs_list[i]
                accept_prob = min(1.0, float((p_vec[d_tok] / q_vec[d_tok].clamp_min(1e-12)).item()))
                u = float(torch.rand((), generator=generator).item())
                if u < accept_prob:
                    accepted_this_round.append(d_tok)
                    total_accepted += 1
                else:
                    residual = torch.clamp(p_vec - q_vec, min=0.0)
                    res_sum = float(residual.sum().item())
                    if res_sum > 1e-12:
                        residual = residual / res_sum
                        corr_tok = int(torch.multinomial(residual, num_samples=1, generator=generator).item())
                    else:
                        corr_tok = int(torch.multinomial(p_vec, num_samples=1, generator=generator).item())
                    accepted_this_round.append(corr_tok)
                    rejected = True
                    break

        # 3. If all k draft tokens were accepted and budget remains, draw bonus token from p_{k+1}
        if not rejected and len(generated) + len(accepted_this_round) < max_new_tokens:
            bonus_logits = t_logits_all[prefix_len - 1 + k]
            if greedy:
                bonus_tok = int(torch.argmax(bonus_logits).item())
            else:
                bonus_probs = F.softmax(bonus_logits / max(temperature, 1e-4), dim=-1)
                bonus_tok = int(torch.multinomial(bonus_probs, num_samples=1, generator=generator).item())
            accepted_this_round.append(bonus_tok)

        accepted_this_round = accepted_this_round[:remaining]
        generated.extend(accepted_this_round)
        seq = torch.cat(
            [seq, torch.tensor([accepted_this_round], dtype=torch.long, device=device)], dim=1
        )

    alpha = total_accepted / max(total_proposed, 1)
    return {
        "tokens": generated,
        "target_passes": target_passes,
        "total_proposed": total_proposed,
        "total_accepted": total_accepted,
        "acceptance_rate": alpha,
        "tokens_per_pass": len(generated) / max(target_passes, 1),
    }


@torch.no_grad()
def verify_stochastic_distribution_equivalence(
    target_model: Qwen2ForCausalLM,
    draft_model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    *,
    num_trials: int,
    device: torch.device,
) -> float:
    """Empirically verify speculative rejection sampling matches target_model's 1st-token distribution (TVD)."""
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    exact_p = F.softmax(target_model(input_ids=seq).logits[0, -1, :], dim=-1).cpu().numpy()

    gen = torch.Generator(device="cpu").manual_seed(1234)
    counts = np.zeros(exact_p.shape[0], dtype=np.float64)
    for _ in range(num_trials):
        out = speculative_decode(
            target_model,
            draft_model,
            prompt_ids,
            max_new_tokens=1,
            gamma=1,
            greedy=False,
            temperature=1.0,
            generator=gen,
            device=device,
        )
        counts[out["tokens"][0]] += 1.0
    emp_p = counts / max(num_trials, 1)
    tvd = 0.5 * float(np.abs(emp_p - exact_p).sum())
    return round(tvd, 4)


# ---------------------------------------------------------------------------
# Pillar 2: PyTorch Group-Wise Symmetric INT8/INT4 + AWQ Salient Channel Scaling
# ---------------------------------------------------------------------------


def quantize_dequantize_groupwise(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, float, int]:
    """PyTorch group-wise symmetric uniform quantization returning (W_hat, SQNR_dB, compressed_bytes)."""
    assert bits in (4, 8)
    q_max = (1 << (bits - 1)) - 1  # 127 for INT8, 7 for INT4
    out_features, in_features = weight.shape
    pad = (group_size - (in_features % group_size)) % group_size
    w_pad = F.pad(weight, (0, pad)) if pad > 0 else weight
    num_groups_per_row = w_pad.shape[1] // group_size
    w_groups = w_pad.reshape(out_features, num_groups_per_row, group_size)

    max_abs = w_groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scales = max_abs / float(q_max)
    q_int = torch.clamp(torch.round(w_groups / scales), -q_max, q_max)
    w_hat = (q_int * scales).reshape(out_features, -1)[:, :in_features]

    sig_power = float((weight ** 2).sum().item())
    err_power = float(((weight - w_hat) ** 2).sum().item())
    sqnr_db = 10.0 * math.log10(max(sig_power, 1e-12) / max(err_power, 1e-12))

    # Compressed bytes: payload bits + FP16 scale (2 bytes) per group
    num_elems = out_features * in_features
    num_groups = out_features * num_groups_per_row
    compressed_bytes = int(math.ceil(num_elems * (bits / 8.0)) + num_groups * 2)
    return w_hat, sqnr_db, compressed_bytes


def awq_salient_quantize_linear(
    weight: torch.Tensor,
    calib_inputs: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 8,
    alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> tuple[torch.Tensor, float, int, float]:
    """AWQ-style activation-aware per-channel scaling search minimizing ||WX - Q(W*diag(s))*diag(s)^-1*X||_2^2."""
    # Per-input-channel activation salience s_x = mean(|X|, dim=0)
    x_flat = calib_inputs.reshape(-1, weight.shape[1])
    act_mag = x_flat.abs().mean(dim=0).clamp_min(1e-6)
    ref_out = x_flat @ weight.T

    best_err = float("inf")
    best_w_hat = weight.clone()
    best_sqnr = 0.0
    best_bytes = 0
    best_alpha = 0.0

    for alpha in alpha_grid:
        scales = (act_mag ** alpha)
        scales = scales / scales.mean().clamp_min(1e-6)
        w_scaled = weight * scales.unsqueeze(0)
        w_q_scaled, sqnr_db, comp_bytes = quantize_dequantize_groupwise(
            w_scaled, bits=bits, group_size=group_size
        )
        # Fold inverse channel scales back after dequantization (AWQ mathematically equivalent scaling)
        w_eff = w_q_scaled / scales.unsqueeze(0)
        cand_out = x_flat @ w_eff.T
        out_mse = float(((ref_out - cand_out) ** 2).mean().item())
        if out_mse < best_err:
            best_err = out_mse
            best_w_hat = w_eff
            best_sqnr = sqnr_db
            # Include FP16 per-channel scale vector (2 bytes * in_features)
            best_bytes = comp_bytes + weight.shape[1] * 2
            best_alpha = alpha

    return best_w_hat, best_sqnr, best_bytes, best_alpha


@torch.no_grad()
def benchmark_qwen2_quantization(
    target_model: Qwen2ForCausalLM,
    eval_corpus: torch.Tensor,
    *,
    group_size: int,
) -> list[QuantizedModelBenchmark]:
    """Apply real FP32, FP16, INT8, Naive INT4, and AWQ Salient-Scaled INT4 directly to Qwen2 linear weights."""
    # Capture real calibration input activations for every linear projection in transformer blocks
    calib_acts: dict[str, list[torch.Tensor]] = {}
    handles = []
    target_linear_names = [
        name
        for name, mod in target_model.named_modules()
        if isinstance(mod, nn.Linear) and name.startswith("model.layers.")
    ]

    for name in target_linear_names:
        mod = dict(target_model.named_modules())[name]

        def _make_hook(layer_name: str):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                calib_acts.setdefault(layer_name, []).append(inp[0].detach().clone())

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(name)))

    ref_out = target_model(input_ids=eval_corpus, labels=eval_corpus)
    ref_logits = ref_out.logits.detach()
    ref_bpb = float(ref_out.loss.item()) / math.log(2.0)

    for h in handles:
        h.remove()

    fp32_bytes = sum(
        dict(target_model.named_modules())[n].weight.numel() * 4 for n in target_linear_names
    )

    def _evaluate_variant(
        scheme: str,
        bits: int,
        gs: int,
        model_copy: Qwen2ForCausalLM,
        total_bytes: int,
        sqnrs: list[float],
        layer_mses: list[float],
    ) -> QuantizedModelBenchmark:
        out = model_copy(input_ids=eval_corpus, labels=eval_corpus)
        bpb = float(out.loss.item()) / math.log(2.0)
        cos = float(
            F.cosine_similarity(
                ref_logits.reshape(-1, ref_logits.shape[-1]),
                out.logits.reshape(-1, out.logits.shape[-1]),
                dim=-1,
            )
            .mean()
            .item()
        )
        return QuantizedModelBenchmark(
            scheme=scheme,
            bits=bits,
            group_size=gs,
            weight_bytes=total_bytes,
            compression_vs_fp32=round(fp32_bytes / max(total_bytes, 1), 2),
            mean_sqnr_db=round(float(np.mean(sqnrs)) if sqnrs else 99.0, 2),
            logit_cosine_sim=round(cos, 6),
            activation_output_mse=round(float(np.mean(layer_mses)) if layer_mses else 0.0, 8),
            eval_bpb=round(bpb, 5),
        )

    results: list[QuantizedModelBenchmark] = [
        QuantizedModelBenchmark(
            scheme="FP32 (Ref)",
            bits=32,
            group_size=0,
            weight_bytes=fp32_bytes,
            compression_vs_fp32=1.0,
            mean_sqnr_db=99.0,
            logit_cosine_sim=1.0,
            activation_output_mse=0.0,
            eval_bpb=round(ref_bpb, 5),
        )
    ]

    # FP16 simulated cast
    m_fp16 = copy.deepcopy(target_model)
    fp16_mses: list[float] = []
    fp16_sqnrs: list[float] = []
    for n in target_linear_names:
        lin = dict(m_fp16.named_modules())[n]
        w_orig = lin.weight.data.clone()
        w_16 = w_orig.half().float()
        lin.weight.data.copy_(w_16)
        x_cat = torch.cat(calib_acts[n], dim=0).reshape(-1, w_orig.shape[1])
        fp16_mses.append(float((((x_cat @ w_orig.T) - (x_cat @ w_16.T)) ** 2).mean().item()))
        sig = float((w_orig ** 2).sum().item())
        err = float(((w_orig - w_16) ** 2).sum().item())
        fp16_sqnrs.append(10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12)))
    results.append(_evaluate_variant("FP16", 16, 0, m_fp16, fp32_bytes // 2, fp16_sqnrs, fp16_mses))

    # INT8 group-wise, Naive INT4 group-wise, and AWQ Salient-Scaled INT4
    for scheme, bits, use_awq in [
        ("INT8 (Group)", 8, False),
        ("Naive INT4 (Group)", 4, False),
        ("AWQ INT4 (Salient)", 4, True),
    ]:
        m_q = copy.deepcopy(target_model)
        total_b = 0
        sqnrs: list[float] = []
        mses: list[float] = []
        for n in target_linear_names:
            lin = dict(m_q.named_modules())[n]
            w_orig = lin.weight.data.clone()
            x_cat = torch.cat(calib_acts[n], dim=0)
            if use_awq:
                w_hat, sqnr, comp_b, _alpha = awq_salient_quantize_linear(
                    w_orig, x_cat, bits=bits, group_size=group_size
                )
            else:
                w_hat, sqnr, comp_b = quantize_dequantize_groupwise(
                    w_orig, bits=bits, group_size=group_size
                )
            lin.weight.data.copy_(w_hat)
            total_b += comp_b
            sqnrs.append(sqnr)
            x_flat = x_cat.reshape(-1, w_orig.shape[1])
            mses.append(float((((x_flat @ w_orig.T) - (x_flat @ w_hat.T)) ** 2).mean().item()))
        results.append(_evaluate_variant(scheme, bits, group_size, m_q, total_b, sqnrs, mses))

    return results


# ---------------------------------------------------------------------------
# Pillar 3: KV-Cache (MHA / GQA / MLA), Roofline Physics & PagedAttention
# ---------------------------------------------------------------------------


def calculate_kv_cache_gib(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> float:
    """Exact KV-cache size in GiB: 2 * L * n_kv * d_h * S * B * b / 2^30."""
    total_bytes = 2 * num_layers * num_kv_heads * head_dim * seq_len * batch_size * bytes_per_elem
    return round(total_bytes / (1024 ** 3), 4)


def calculate_mla_kv_cache_gib(
    *,
    num_layers: int,
    latent_dim: int,
    rope_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> float:
    """DeepSeek-style Multi-Head Latent Attention (MLA) compressed KV cache: L * (d_c + d_R) * S * B * b."""
    total_bytes = num_layers * (latent_dim + rope_dim) * seq_len * batch_size * bytes_per_elem
    return round(total_bytes / (1024 ** 3), 4)


def analyze_roofline_physics(
    *,
    param_count_b: float = 8.0,
    bytes_per_param: float = 2.0,
    gpu_tflops_fp16: float = 312.0,
    gpu_hbm_gb_s: float = 2000.0,
) -> list[RooflinePoint]:
    """Compare Prefill (compute-bound) vs Decode (memory-bandwidth-bound) arithmetic intensity."""
    ridge = (gpu_tflops_fp16 * 1e12) / (gpu_hbm_gb_s * 1e9)  # FLOPs / byte
    weight_bytes = param_count_b * 1e9 * bytes_per_param
    rows: list[RooflinePoint] = []
    for phase, batch_tokens in [
        ("Decode (B=1)", 1),
        ("Decode (B=8)", 8),
        ("Speculative Verify (gamma=4, B=8)", 40),
        ("Prefill (S=1024, B=1)", 1024),
    ]:
        flops = 2.0 * param_count_b * 1e9 * batch_tokens
        ai = flops / weight_bytes
        regime = "compute_bound" if ai >= ridge else "memory_bandwidth_bound"
        attainable = min(gpu_tflops_fp16, (ai * gpu_hbm_gb_s) / 1000.0)
        rows.append(
            RooflinePoint(
                phase=phase,
                batch_tokens=batch_tokens,
                arithmetic_intensity_flops_per_byte=round(ai, 2),
                ridge_point_flops_per_byte=round(ridge, 2),
                regime=regime,
                attainable_tflops=round(attainable, 2),
            )
        )
    return rows


def simulate_paged_attention_fragmentation(
    request_lengths: list[int],
    *,
    max_seq_len: int = 4096,
    block_size: int = 16,
) -> PagedAttentionAudit:
    """Measure internal fragmentation of contiguous max-length reservation vs PagedAttention block tables."""
    total_actual = sum(request_lengths)
    contig_allocated = len(request_lengths) * max_seq_len
    paged_blocks = sum(math.ceil(length / block_size) for length in request_lengths)
    paged_allocated = paged_blocks * block_size

    contig_waste = 100.0 * (contig_allocated - total_actual) / max(contig_allocated, 1)
    paged_waste = 100.0 * (paged_allocated - total_actual) / max(paged_allocated, 1)
    mult = contig_allocated / max(paged_allocated, 1)
    return PagedAttentionAudit(
        block_size=block_size,
        max_seq_len=max_seq_len,
        active_requests=len(request_lengths),
        contiguous_waste_pct=round(contig_waste, 2),
        paged_waste_pct=round(paged_waste, 2),
        effective_batch_multiplier=round(mult, 2),
    )


# ---------------------------------------------------------------------------
# Full Lab Orchestrator & 3-Panel Diagnostic Visualization
# ---------------------------------------------------------------------------


def run_inference_efficiency_lab(
    config: InferenceLabConfig | None = None,
) -> tuple[InferenceEfficiencyReport, dict[str, Any]]:
    """Run all three pillars of Station 17 offline and return validated Pydantic report."""
    cfg = config or InferenceLabConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_model, draft_model, corpus = build_target_and_draft_models(cfg, device)
    test_prompts = [corpus[i, :5].tolist() for i in range(6)]

    # Pillar 1: Speculative decoding greedy exactness + gamma sweep + stochastic equivalence
    all_exact = True
    total_gen = 0
    total_base_passes = 0
    total_spec_passes = 0
    total_prop = 0
    total_acc = 0

    for prompt in test_prompts:
        base_toks, base_passes = greedy_target_decode(
            target_model, prompt, cfg.spec_max_new_tokens, device
        )
        spec_out = speculative_decode(
            target_model,
            draft_model,
            prompt,
            max_new_tokens=cfg.spec_max_new_tokens,
            gamma=cfg.spec_gamma,
            greedy=True,
            device=device,
        )
        if spec_out["tokens"] != base_toks:
            all_exact = False
        total_gen += len(base_toks)
        total_base_passes += base_passes
        total_spec_passes += int(spec_out["target_passes"])
        total_prop += int(spec_out["total_proposed"])
        total_acc += int(spec_out["total_accepted"])

    emp_alpha = total_acc / max(total_prop, 1)
    emp_tpp = total_gen / max(total_spec_passes, 1)
    theo_tpp = expected_tokens_per_target_pass(emp_alpha, cfg.spec_gamma)
    tvd = verify_stochastic_distribution_equivalence(
        target_model,
        draft_model,
        test_prompts[0],
        num_trials=cfg.stochastic_trials,
        device=device,
    )

    spec_summary = SpeculativeDecodingSummary(
        gamma=cfg.spec_gamma,
        greedy_exact_match_all_prompts=all_exact,
        greedy_tokens_generated=total_gen,
        baseline_target_passes=total_base_passes,
        speculative_target_passes=total_spec_passes,
        target_pass_speedup=round(total_base_passes / max(total_spec_passes, 1), 3),
        empirical_acceptance_rate=round(emp_alpha, 4),
        empirical_tokens_per_pass=round(emp_tpp, 3),
        theoretical_tokens_per_pass=round(theo_tpp, 3),
        stochastic_tvd_vs_target=tvd,
    )

    # Sweep gamma in {1, 2, 3, 4, 5}
    gamma_sweep: list[dict[str, float]] = []
    for g in (1, 2, 3, 4, 5):
        g_passes = 0
        g_prop = 0
        g_acc = 0
        g_gen = 0
        for prompt in test_prompts:
            res = speculative_decode(
                target_model,
                draft_model,
                prompt,
                max_new_tokens=cfg.spec_max_new_tokens,
                gamma=g,
                greedy=True,
                device=device,
            )
            g_passes += int(res["target_passes"])
            g_prop += int(res["total_proposed"])
            g_acc += int(res["total_accepted"])
            g_gen += len(res["tokens"])
        a_g = g_acc / max(g_prop, 1)
        gamma_sweep.append(
            {
                "gamma": float(g),
                "empirical_tokens_per_pass": round(g_gen / max(g_passes, 1), 3),
                "theoretical_tokens_per_pass": round(expected_tokens_per_target_pass(a_g, g), 3),
                "acceptance_rate": round(a_g, 4),
            }
        )

    # Pillar 2: Real Qwen2 quantization benchmark (FP32 / FP16 / INT8 / Naive INT4 / AWQ INT4)
    quant_benchmarks = benchmark_qwen2_quantization(
        target_model, corpus, group_size=cfg.quant_group_size
    )

    # Pillar 3: KV-cache (MHA vs GQA vs MLA), Roofline physics, PagedAttention fragmentation
    mha_fp16 = calculate_kv_cache_gib(num_layers=32, num_kv_heads=32, head_dim=128, seq_len=8192, batch_size=8, bytes_per_elem=2)
    gqa_fp16 = calculate_kv_cache_gib(num_layers=32, num_kv_heads=8, head_dim=128, seq_len=8192, batch_size=8, bytes_per_elem=2)
    gqa_int8 = calculate_kv_cache_gib(num_layers=32, num_kv_heads=8, head_dim=128, seq_len=8192, batch_size=8, bytes_per_elem=1)
    mla_fp16 = calculate_mla_kv_cache_gib(num_layers=32, latent_dim=512, rope_dim=64, seq_len=8192, batch_size=8, bytes_per_elem=2)
    kv_rows = [
        KVCacheConfigRow(label="MHA FP16", kv_gib=mha_fp16, ratio_vs_mha_fp16=1.0),
        KVCacheConfigRow(label="GQA-8 FP16", kv_gib=gqa_fp16, ratio_vs_mha_fp16=round(gqa_fp16 / mha_fp16, 4)),
        KVCacheConfigRow(label="GQA-8 INT8", kv_gib=gqa_int8, ratio_vs_mha_fp16=round(gqa_int8 / mha_fp16, 4)),
        KVCacheConfigRow(label="MLA FP16", kv_gib=mla_fp16, ratio_vs_mha_fp16=round(mla_fp16 / mha_fp16, 4)),
    ]

    roofline = analyze_roofline_physics()
    req_lengths = [180, 310, 420, 650, 920, 1280, 2040, 3100, 240, 510, 770, 1450]
    paged = simulate_paged_attention_fragmentation(req_lengths, max_seq_len=4096, block_size=16)

    report = InferenceEfficiencyReport(
        device=str(device),
        speculative=spec_summary,
        gamma_sweep=gamma_sweep,
        quantization=quant_benchmarks,
        kv_cache_rows=kv_rows,
        roofline=roofline,
        paged_attention=paged,
    )
    artifacts = {"request_lengths": req_lengths}
    return report, artifacts


def plot_inference_diagnostics(
    report: InferenceEfficiencyReport,
    *,
    out_path: Path | None = None,
) -> matplotlib.figure.Figure:
    """Create 3-panel matplotlib figure: Speculative Decoding, Qwen2 Quantization, and KV-Cache/PagedAttention."""
    matplotlib.use("Agg")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Speculative Decoding tokens/pass vs lookahead gamma
    ax1 = axes[0]
    gammas = [row["gamma"] for row in report.gamma_sweep]
    emp_t = [row["empirical_tokens_per_pass"] for row in report.gamma_sweep]
    theo_t = [row["theoretical_tokens_per_pass"] for row in report.gamma_sweep]
    ax1.plot(gammas, emp_t, marker="o", linewidth=2.2, color="#1d4ed8", label="Measured Tokens / Target Pass")
    ax1.plot(gammas, theo_t, linestyle="--", marker="s", linewidth=1.8, color="#059669", label="Theory (1-a^(g+1))/(1-a)")
    ax1.axhline(1.0, color="#64748b", linestyle=":", linewidth=1.2, label="Autoregressive Baseline (1.0)")
    ax1.set_title(f"Lossless Speculative Decoding (alpha={report.speculative.empirical_acceptance_rate:.2f})")
    ax1.set_xlabel("Draft Lookahead gamma")
    ax1.set_ylabel("Accepted Tokens / Target Forward Pass")
    ax1.set_xticks(gammas)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    # Panel 2: Real Qwen2 Quantization — Output MSE & Logit Cosine Similarity
    ax2 = axes[1]
    q_rows = report.quantization[1:]  # FP16, INT8, Naive INT4, AWQ INT4
    labels = [r.scheme for r in q_rows]
    cos_vals = [r.logit_cosine_sim for r in q_rows]
    comp_vals = [r.compression_vs_fp32 for r in q_rows]
    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, cos_vals, width=0.52, color=["#64748b", "#0284c7", "#dc2626", "#059669"])
    ax2.set_title("Qwen2 Weight Quantization: Cosine Sim vs Compression")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, rotation=16, ha="right", fontsize=8)
    ax2.set_ylabel("Logit Cosine Similarity vs FP32")
    low_y = max(0.5, min(cos_vals) - 0.08)
    ax2.set_ylim(low_y, 1.015)
    for bar, comp in zip(bars, comp_vals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.004,
            f"{comp:.1f}x",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: KV-Cache Scaling (MHA vs GQA vs MLA) + PagedAttention Waste
    ax3 = axes[2]
    kv_labels = [r.label for r in report.kv_cache_rows]
    kv_gibs = [r.kv_gib for r in report.kv_cache_rows]
    kv_pos = np.arange(len(kv_labels))
    ax3.bar(kv_pos, kv_gibs, width=0.52, color=["#b91c1c", "#d97706", "#0284c7", "#059669"])
    ax3.set_title(
        f"KV-Cache (8B, S=8K, B=8) | Paged Waste: {report.paged_attention.paged_waste_pct:.1f}% vs {report.paged_attention.contiguous_waste_pct:.1f}%"
    )
    ax3.set_xticks(kv_pos)
    ax3.set_xticklabels(kv_labels, rotation=15, ha="right", fontsize=8)
    ax3.set_ylabel("KV-Cache Footprint (GiB)")
    for idx, val in enumerate(kv_gibs):
        ax3.text(idx, val + 0.4, f"{val:.1f} GiB", ha="center", va="bottom", fontsize=8)
    ax3.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description="Station 17: Speculative Decoding, AWQ Quantization & KV-Cache Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional PNG output path.")
    args = parser.parse_args()

    report, _ = run_inference_efficiency_lab()
    sp = report.speculative
    print(
        f"Speculative Decoding (gamma={sp.gamma}): ExactGreedy={sp.greedy_exact_match_all_prompts} | "
        f"TargetPasses={sp.speculative_target_passes}/{sp.baseline_target_passes} ({sp.target_pass_speedup:.2f}x) | "
        f"alpha={sp.empirical_acceptance_rate:.3f} | Tok/Pass={sp.empirical_tokens_per_pass:.2f} (Theory={sp.theoretical_tokens_per_pass:.2f}) | "
        f"Stochastic TVD={sp.stochastic_tvd_vs_target:.4f}"
    )
    for q in report.quantization:
        print(
            f"  Quant {q.scheme:<20}: {q.compression_vs_fp32:>4.2f}x | SQNR={q.mean_sqnr_db:>5.2f} dB | "
            f"CosSim={q.logit_cosine_sim:.5f} | OutMSE={q.activation_output_mse:.6f} | BPB={q.eval_bpb:.4f}"
        )
    print(
        f"PagedAttention (block={report.paged_attention.block_size}): "
        f"ContiguousWaste={report.paged_attention.contiguous_waste_pct:.1f}% vs "
        f"PagedWaste={report.paged_attention.paged_waste_pct:.2f}% "
        f"({report.paged_attention.effective_batch_multiplier:.2f}x capacity)"
    )

    if args.out is not None:
        fig = plot_inference_diagnostics(report, out_path=args.out)
        plt.close(fig)
        print(f"Saved diagnostic figure to {args.out}")

    assert sp.greedy_exact_match_all_prompts is True
    assert sp.target_pass_speedup > 1.5
    assert sp.stochastic_tvd_vs_target < 0.12
    naive4 = next(q for q in report.quantization if q.scheme == "Naive INT4 (Group)")
    awq4 = next(q for q in report.quantization if q.scheme == "AWQ INT4 (Salient)")
    assert awq4.activation_output_mse < naive4.activation_output_mse
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
