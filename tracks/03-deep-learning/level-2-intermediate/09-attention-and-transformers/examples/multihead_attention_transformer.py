#!/usr/bin/env python3
"""Station 09 Lab: Modern 2026 Mini-GPT Block (RoPE, GQA, RMSNorm, SwiGLU, SDPA, KV-Cache)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import einops
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field

torch.set_num_threads(1)


class AttentionLabConfig(BaseModel):
    """Deterministic configuration for Station 09 Attention & Transformer Lab."""

    model_config = ConfigDict(frozen=True)

    vocab_size: int = Field(default=20, ge=8)
    d_model: int = Field(default=48, ge=16)
    n_heads: int = Field(default=4, ge=2)
    n_kv_heads: int = Field(default=2, ge=1)
    d_ff: int = Field(default=96, ge=32)
    n_layers: int = Field(default=2, ge=1)
    max_seq_len: int = Field(default=64, ge=16)
    rope_theta: float = Field(default=10000.0, gt=10.0)
    pattern_len: int = Field(default=4, ge=2)
    train_steps: int = Field(default=80, ge=10)
    batch_size: int = Field(default=32, ge=8)
    lr: float = Field(default=8e-3, gt=0.0)
    seed: int = 42


class AttentionLabReport(BaseModel):
    """Structured Pydantic v2 verification report for Station 09."""

    model_config = ConfigDict(frozen=True)

    rope_relative_max_diff: float
    rope_norm_max_diff: float
    gqa_sdpa_causal_max_diff: float
    gqa_sdpa_padded_max_diff: float
    causal_future_weight_max: float
    pad_key_weight_max: float
    kv_cache_parity_max_diff: float
    kv_cache_gqa_memory_ratio: float
    train_initial_loss: float
    train_final_loss: float
    train_loss_drop_ratio: float
    train_copy_accuracy: float
    causal_future_peeking_diff: float


def set_deterministic_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) rotation tables of shape (max_seq_len, head_dim // 2)."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    half_dim = head_dim // 2
    idx = torch.arange(0, half_dim, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (2.0 * idx / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int = 0,
) -> torch.Tensor:
    """Apply 2D paired Rotary Positional Embeddings to tensor of shape (B, H, S, D)."""
    seq_len = x.shape[2]
    cos_slice = cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    sin_slice = sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)

    x_pairs = einops.rearrange(x, "b h s (d two) -> b h s d two", two=2)
    x_even = x_pairs[..., 0]
    x_odd = x_pairs[..., 1]

    rot_even = x_even * cos_slice - x_odd * sin_slice
    rot_odd = x_even * sin_slice + x_odd * cos_slice
    stacked = torch.stack((rot_even, rot_odd), dim=-1)
    return einops.rearrange(stacked, "b h s d two -> b h s (d two)")


def verify_rope_relative_invariance(
    head_dim: int = 16,
    max_seq_len: int = 32,
    theta: float = 10000.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Prove q_m^T k_n depends strictly on relative offset (m - n) and preserves norms."""
    set_deterministic_seed(seed)
    cos, sin = precompute_rope_freqs(head_dim, max_seq_len, theta=theta)

    q_vec = torch.randn(1, 1, 1, head_dim)
    k_vec = torch.randn(1, 1, 1, head_dim)

    base_m, base_n = 7, 3
    q_base = apply_rope(q_vec, cos, sin, start_pos=base_m)
    k_base = apply_rope(k_vec, cos, sin, start_pos=base_n)
    base_dot = float((q_base * k_base).sum().item())

    rel_diffs: list[float] = []
    norm_diffs: list[float] = []
    q_norm = float(q_vec.norm().item())
    for shift in (1, 3, 5, 9, 14):
        q_shifted = apply_rope(q_vec, cos, sin, start_pos=base_m + shift)
        k_shifted = apply_rope(k_vec, cos, sin, start_pos=base_n + shift)
        shifted_dot = float((q_shifted * k_shifted).sum().item())
        rel_diffs.append(abs(shifted_dot - base_dot))
        norm_diffs.append(abs(float(q_shifted.norm().item()) - q_norm))

    return {
        "relative_max_diff": max(rel_diffs),
        "norm_max_diff": max(norm_diffs),
        "shifts_tested": [1, 3, 5, 9, 14],
    }


def _expand_kv_heads(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads across query groups using einops: (B, H_kv, S, D) -> (B, H_kv*n_rep, S, D)."""
    if n_rep == 1:
        return x
    return einops.repeat(x, "b h_kv s d -> b (h_kv rep) s d", rep=n_rep)


def manual_gqa_scaled_dot_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = True,
    key_padding_mask: torch.Tensor | None = None,
    query_start_pos: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit Grouped-Query Scaled Dot-Product Attention returning (context, attn_weights)."""
    _, n_heads, q_len, head_dim = q.shape
    _, n_kv_heads, k_len, _ = k.shape
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

    n_rep = n_heads // n_kv_heads
    k_exp = _expand_kv_heads(k, n_rep)
    v_exp = _expand_kv_heads(v, n_rep)

    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale

    if is_causal:
        q_pos = torch.arange(query_start_pos, query_start_pos + q_len, device=q.device)
        k_pos = torch.arange(0, k_len, device=q.device)
        causal_forbidden = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
        scores = scores.masked_fill(causal_forbidden.unsqueeze(0).unsqueeze(0), float("-inf"))

    if key_padding_mask is not None:
        # key_padding_mask: (B, k_len) bool where True means VALID token, False means PAD
        pad_forbidden = ~key_padding_mask[:, None, None, :]
        scores = scores.masked_fill(pad_forbidden, float("-inf"))

    attn_weights = torch.softmax(scores, dim=-1)
    context = torch.matmul(attn_weights, v_exp)
    return context, attn_weights


class GroupedQueryAttention(nn.Module):
    """Multi-Head & Grouped-Query Attention with W_Q/W_K/W_V/W_O, RoPE, SDPA, and KV-Cache."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if n_heads % n_kv_heads != 0:
            raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.w_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.w_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        start_pos: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        key_padding_mask: torch.Tensor | None = None,
        use_sdpa: bool = True,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        q = einops.rearrange(self.w_q(x), "b s (h d) -> b h s d", h=self.n_heads)
        k = einops.rearrange(self.w_k(x), "b s (h d) -> b h s d", h=self.n_kv_heads)
        v = einops.rearrange(self.w_v(x), "b s (h d) -> b h s d", h=self.n_kv_heads)

        q = apply_rope(q, cos, sin, start_pos=start_pos)
        k = apply_rope(k, cos, sin, start_pos=start_pos)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        attn_weights: torch.Tensor | None = None
        if use_sdpa and not return_weights:
            k_exp = _expand_kv_heads(k, self.n_rep)
            v_exp = _expand_kv_heads(v, self.n_rep)
            q_len = q.shape[2]
            k_len = k.shape[2]

            if key_padding_mask is None and is_causal and start_pos == 0 and q_len == k_len:
                context = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
            else:
                allow_mask = torch.ones((q.shape[0], 1, q_len, k_len), dtype=torch.bool, device=q.device)
                if is_causal:
                    q_pos = torch.arange(start_pos, start_pos + q_len, device=q.device)
                    k_pos = torch.arange(0, k_len, device=q.device)
                    allow_mask = allow_mask & (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
                if key_padding_mask is not None:
                    allow_mask = allow_mask & key_padding_mask[:, None, None, :]
                context = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=allow_mask)
        else:
            context, attn_weights = manual_gqa_scaled_dot_product(
                q,
                k,
                v,
                is_causal=is_causal,
                key_padding_mask=key_padding_mask,
                query_start_pos=start_pos,
            )

        merged = einops.rearrange(context, "b h s d -> b s (h d)")
        out = self.w_o(merged)
        return out, new_cache, attn_weights


class SwiGLUFFN(nn.Module):
    """Modern SwiGLU Feed-Forward Network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MiniGPTBlock(nn.Module):
    """Pre-Norm RMSNorm + RoPE GQA + SwiGLU Transformer Block."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_model)
        self.attn = GroupedQueryAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads)
        self.ffn_norm = nn.RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        start_pos: int = 0,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        is_causal: bool = True,
        key_padding_mask: torch.Tensor | None = None,
        use_sdpa: bool = True,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
        attn_out, new_cache, attn_weights = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            start_pos=start_pos,
            kv_cache=kv_cache,
            is_causal=is_causal,
            key_padding_mask=key_padding_mask,
            use_sdpa=use_sdpa,
            return_weights=return_weights,
        )
        h = x + attn_out
        out = h + self.ffn(self.ffn_norm(h))
        return out, new_cache, attn_weights


class MiniGPT(nn.Module):
    """Compact 2026 Mini-GPT Decoder with Pre-Norm RMSNorm, RoPE, GQA, SwiGLU, and KV-Cache."""

    def __init__(self, config: AttentionLabConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.d_model // config.n_heads
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [
                MiniGPTBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_kv_heads=config.n_kv_heads,
                    d_ff=config.d_ff,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(self.head_dim, config.max_seq_len, theta=config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        start_pos: int = 0,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        key_padding_mask: torch.Tensor | None = None,
        use_sdpa: bool = True,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor | None]]:
        h = self.tok_emb(tokens)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        weights_list: list[torch.Tensor | None] = []

        for idx, block in enumerate(self.blocks):
            layer_cache = None if kv_caches is None else kv_caches[idx]
            h, updated_cache, attn_w = block(
                h,
                self.rope_cos,
                self.rope_sin,
                start_pos=start_pos,
                kv_cache=layer_cache,
                is_causal=True,
                key_padding_mask=key_padding_mask,
                use_sdpa=use_sdpa,
                return_weights=return_weights,
            )
            new_caches.append(updated_cache)
            weights_list.append(attn_w)

        logits = self.lm_head(self.final_norm(h))
        return logits, new_caches, weights_list


def verify_gqa_sdpa_parity(config: AttentionLabConfig, device: torch.device) -> dict[str, Any]:
    """Verify manual GQA matches F.scaled_dot_product_attention (< 1e-5) for causal & padded inputs."""
    set_deterministic_seed(config.seed)
    attn = GroupedQueryAttention(config.d_model, config.n_heads, config.n_kv_heads).to(device).eval()
    cos, sin = precompute_rope_freqs(attn.head_dim, config.max_seq_len, theta=config.rope_theta, device=device)

    x = torch.randn(2, 10, config.d_model, device=device)
    with torch.no_grad():
        out_manual, _, weights_causal = attn(x, cos, sin, is_causal=True, use_sdpa=False, return_weights=True)
        out_sdpa, _, _ = attn(x, cos, sin, is_causal=True, use_sdpa=True, return_weights=False)
        causal_diff = float((out_manual - out_sdpa).abs().max().item())

        assert weights_causal is not None
        triu_mask = torch.triu(torch.ones((10, 10), dtype=torch.bool, device=device), diagonal=1)
        future_max = float(weights_causal[:, :, triu_mask].abs().max().item())
        row_sum_err = float((weights_causal.sum(dim=-1) - 1.0).abs().max().item())

        # Non-causal + key padding mask parity test (e.g., encoder/bidirectional padded sequence)
        key_pad = torch.tensor(
            [
                [True, True, True, True, True, True, True, False, False, False],
                [True, True, True, True, True, False, False, False, False, False],
            ],
            dtype=torch.bool,
            device=device,
        )
        out_pad_manual, _, weights_pad = attn(
            x,
            cos,
            sin,
            is_causal=False,
            key_padding_mask=key_pad,
            use_sdpa=False,
            return_weights=True,
        )
        out_pad_sdpa, _, _ = attn(
            x,
            cos,
            sin,
            is_causal=False,
            key_padding_mask=key_pad,
            use_sdpa=True,
            return_weights=False,
        )
        padded_diff = float((out_pad_manual - out_pad_sdpa).abs().max().item())
        assert weights_pad is not None
        pad_key_max = max(
            float(weights_pad[0, :, :, 7:].abs().max().item()),
            float(weights_pad[1, :, :, 5:].abs().max().item()),
        )

    return {
        "gqa_sdpa_causal_max_diff": causal_diff,
        "gqa_sdpa_padded_max_diff": padded_diff,
        "causal_future_weight_max": future_max,
        "pad_key_weight_max": pad_key_max,
        "row_sum_err": row_sum_err,
    }


def verify_kv_cache_parity(model: MiniGPT, device: torch.device, seq_len: int = 12) -> dict[str, Any]:
    """Prove incremental single-token KV-Cache decoding equals full-sequence forward (< 1e-5)."""
    set_deterministic_seed(model.config.seed + 7)
    model.eval()
    tokens = torch.randint(0, model.config.vocab_size, (2, seq_len), device=device)

    with torch.no_grad():
        full_logits, _, _ = model(tokens, start_pos=0, kv_caches=None, use_sdpa=True)

        caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        step_logits: list[torch.Tensor] = []
        for t in range(seq_len):
            tok_t = tokens[:, t : t + 1]
            logits_t, caches, _ = model(tok_t, start_pos=t, kv_caches=caches, use_sdpa=True)
            step_logits.append(logits_t)

        cached_logits = torch.cat(step_logits, dim=1)
        max_diff = float((full_logits - cached_logits).abs().max().item())

        assert caches is not None
        k_shape = tuple(caches[0][0].shape)
        v_shape = tuple(caches[0][1].shape)

    return {
        "kv_cache_parity_max_diff": max_diff,
        "cached_k_shape": k_shape,
        "cached_v_shape": v_shape,
        "kv_cache_gqa_memory_ratio": model.config.n_kv_heads / model.config.n_heads,
    }


def analyze_scaling_and_kv_memory(
    seq_lengths: tuple[int, ...] = (128, 512, 2048, 8192, 32768),
    *,
    n_layers: int = 32,
    n_heads: int = 32,
    n_kv_heads_gqa: int = 8,
    head_dim: int = 128,
    bytes_per_elem: int = 2,
) -> dict[str, Any]:
    """Compute O(S^2) attention-matrix memory and MHA vs GQA vs MQA KV-Cache memory in MB."""
    mb = 1024.0 * 1024.0
    attn_matrix_mb: list[float] = []
    kv_mha_mb: list[float] = []
    kv_gqa_mb: list[float] = []
    kv_mqa_mb: list[float] = []

    for s in seq_lengths:
        # Single layer, single sequence attention score matrix: H_q * S * S * bytes
        attn_matrix_mb.append((n_heads * s * s * bytes_per_elem) / mb)
        # All layers K + V cache: 2 * n_layers * n_kv_heads * S * head_dim * bytes
        kv_mha_mb.append((2 * n_layers * n_heads * s * head_dim * bytes_per_elem) / mb)
        kv_gqa_mb.append((2 * n_layers * n_kv_heads_gqa * s * head_dim * bytes_per_elem) / mb)
        kv_mqa_mb.append((2 * n_layers * 1 * s * head_dim * bytes_per_elem) / mb)

    return {
        "seq_lengths": list(seq_lengths),
        "attn_matrix_mb": attn_matrix_mb,
        "kv_mha_mb": kv_mha_mb,
        "kv_gqa_mb": kv_gqa_mb,
        "kv_mqa_mb": kv_mqa_mb,
        "gqa_to_mha_ratio": n_kv_heads_gqa / n_heads,
        "mqa_to_mha_ratio": 1.0 / n_heads,
    }


def make_copy_recall_batch(
    batch_size: int,
    pattern_len: int,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic copy/recall sequences: [p0..p_{L-1}, SEP, p0..p_{L-1}] shifted for next-token LM."""
    sep_token = vocab_size - 1
    prefix = torch.randint(1, vocab_size - 1, (batch_size, pattern_len), device=device)
    sep = torch.full((batch_size, 1), sep_token, dtype=torch.long, device=device)
    full_seq = torch.cat([prefix, sep, prefix], dim=1)
    inputs = full_seq[:, :-1]
    targets = full_seq[:, 1:]
    return inputs, targets


def train_minigpt_copy_task(
    config: AttentionLabConfig,
    device: torch.device,
) -> tuple[MiniGPT, dict[str, Any]]:
    """Train Mini-GPT on synthetic copy/recall and prove loss drop + zero future peeking."""
    set_deterministic_seed(config.seed)
    model = MiniGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-2)

    losses: list[float] = []
    p_len = config.pattern_len
    model.train()
    for _ in range(config.train_steps):
        inp, tgt = make_copy_recall_batch(config.batch_size, p_len, config.vocab_size, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _, _ = model(inp, use_sdpa=True)
        # Focus loss on predicting the copied suffix after SEP (positions p_len .. 2*p_len - 1)
        copy_logits = logits[:, p_len:, :]
        copy_targets = tgt[:, p_len:]
        loss = F.cross_entropy(copy_logits.reshape(-1, config.vocab_size), copy_targets.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        eval_inp, eval_tgt = make_copy_recall_batch(64, p_len, config.vocab_size, device)
        eval_logits, _, attn_weights = model(eval_inp, use_sdpa=False, return_weights=True)
        preds = eval_logits[:, p_len:, :].argmax(dim=-1)
        copy_acc = float((preds == eval_tgt[:, p_len:]).float().mean().item())

        # Strict causal non-peeking proof: modify tokens at positions > pivot and verify logits <= pivot are unchanged
        pivot = p_len
        perturbed_inp = eval_inp[:4].clone()
        perturbed_inp[:, pivot + 1 :] = (perturbed_inp[:, pivot + 1 :] + 3) % (config.vocab_size - 1)
        logits_orig, _, _ = model(eval_inp[:4], use_sdpa=True)
        logits_pert, _, _ = model(perturbed_inp, use_sdpa=True)
        future_peeking_diff = float((logits_orig[:, : pivot + 1, :] - logits_pert[:, : pivot + 1, :]).abs().max().item())

        assert attn_weights[-1] is not None
        sample_heatmap = attn_weights[-1][0, 0].detach().cpu().numpy()

    return model, {
        "loss_curve": losses,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "loss_drop_ratio": (losses[0] - losses[-1]) / max(losses[0], 1e-8),
        "copy_accuracy": copy_acc,
        "causal_future_peeking_diff": future_peeking_diff,
        "sample_attention_heatmap": sample_heatmap,
    }


def run_attention_transformers_lab(
    config: AttentionLabConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run all Station 09 experiments and return structured diagnostics + Pydantic summary."""
    cfg = config or AttentionLabConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rope_stats = verify_rope_relative_invariance(head_dim=cfg.d_model // cfg.n_heads, theta=cfg.rope_theta, seed=cfg.seed)
    parity_stats = verify_gqa_sdpa_parity(cfg, dev)
    model, train_stats = train_minigpt_copy_task(cfg, dev)
    kv_stats = verify_kv_cache_parity(model, dev, seq_len=2 * cfg.pattern_len + 2)
    scaling_stats = analyze_scaling_and_kv_memory()

    summary = AttentionLabReport(
        rope_relative_max_diff=rope_stats["relative_max_diff"],
        rope_norm_max_diff=rope_stats["norm_max_diff"],
        gqa_sdpa_causal_max_diff=parity_stats["gqa_sdpa_causal_max_diff"],
        gqa_sdpa_padded_max_diff=parity_stats["gqa_sdpa_padded_max_diff"],
        causal_future_weight_max=parity_stats["causal_future_weight_max"],
        pad_key_weight_max=parity_stats["pad_key_weight_max"],
        kv_cache_parity_max_diff=kv_stats["kv_cache_parity_max_diff"],
        kv_cache_gqa_memory_ratio=kv_stats["kv_cache_gqa_memory_ratio"],
        train_initial_loss=train_stats["initial_loss"],
        train_final_loss=train_stats["final_loss"],
        train_loss_drop_ratio=train_stats["loss_drop_ratio"],
        train_copy_accuracy=train_stats["copy_accuracy"],
        causal_future_peeking_diff=train_stats["causal_future_peeking_diff"],
    )

    return {
        "config": cfg.model_dump(),
        "summary": summary.model_dump(),
        "rope": rope_stats,
        "gqa_sdpa_parity": parity_stats,
        "kv_cache": kv_stats,
        "scaling": scaling_stats,
        "training": train_stats,
    }


def plot_attention_diagnostics(report: dict[str, Any], out_path: Path | None = None) -> Any:
    """Render 3-panel diagnostic plot: Causal Heatmap, O(S^2) vs GQA KV-Cache Scaling, and Loss Curve."""
    import matplotlib

    if out_path is not None:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=130)

    # Panel 1: Learned Causal Attention Heatmap
    heatmap = report["training"]["sample_attention_heatmap"]
    im = axes[0].imshow(heatmap, cmap="viridis", aspect="auto", vmin=0.0, vmax=float(heatmap.max()))
    axes[0].set_title("Learned Causal GQA Attention (Layer 2, Head 0)")
    axes[0].set_xlabel("Key Position (j)")
    axes[0].set_ylabel("Query Position (i)")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel 2: O(S^2) Attention Matrix vs MHA/GQA/MQA KV-Cache Memory
    sc = report["scaling"]
    seq_lens = sc["seq_lengths"]
    axes[1].loglog(seq_lens, sc["attn_matrix_mb"], marker="o", linewidth=2.0, label="Attn Matrix O(S^2) (1 layer)")
    axes[1].loglog(seq_lens, sc["kv_mha_mb"], marker="s", linewidth=2.0, label="KV-Cache MHA (32 KV heads)")
    axes[1].loglog(seq_lens, sc["kv_gqa_mb"], marker="^", linewidth=2.0, label="KV-Cache GQA (8 KV heads, 4x smaller)")
    axes[1].loglog(seq_lens, sc["kv_mqa_mb"], marker="d", linewidth=1.8, linestyle="--", label="KV-Cache MQA (1 KV head)")
    axes[1].set_title("Memory Scaling: O(S^2) vs GQA KV-Cache")
    axes[1].set_xlabel("Sequence Length (S)")
    axes[1].set_ylabel("Memory (MB, BF16)")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper left")

    # Panel 3: Real Mini-GPT Training Loss Curve
    losses = report["training"]["loss_curve"]
    steps = np.arange(1, len(losses) + 1)
    axes[2].plot(steps, losses, color="#1f77b4", linewidth=2.2, label="Copy-Recall CE Loss")
    axes[2].set_title("Mini-GPT Training (RoPE + GQA + RMSNorm + SwiGLU)")
    axes[2].set_xlabel("AdamW Step")
    axes[2].set_ylabel("Cross-Entropy Loss")
    axes[2].grid(True, alpha=0.3)
    s = report["summary"]
    axes[2].text(
        0.04,
        0.95,
        f"Copy Acc: {s['train_copy_accuracy']:.1%}\n"
        f"KV-Cache Diff: {s['kv_cache_parity_max_diff']:.1e}\n"
        f"SDPA Parity: {s['gqa_sdpa_causal_max_diff']:.1e}\n"
        f"Future Peek: {s['causal_future_peeking_diff']:.1e}",
        transform=axes[2].transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f9fc", "edgecolor": "#cbd5e1"},
    )
    axes[2].legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Station 09: Attention & Modern Mini-GPT Lab")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save diagnostic PNG figure.")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = run_attention_transformers_lab(device=device)
    s = report["summary"]
    print(
        f"[RoPE] rel_invariance_diff={s['rope_relative_max_diff']:.2e} | "
        f"norm_diff={s['rope_norm_max_diff']:.2e}"
    )
    print(
        f"[GQA vs SDPA] causal_diff={s['gqa_sdpa_causal_max_diff']:.2e} | "
        f"padded_diff={s['gqa_sdpa_padded_max_diff']:.2e} | "
        f"future_w_max={s['causal_future_weight_max']:.2e} | pad_w_max={s['pad_key_weight_max']:.2e}"
    )
    print(
        f"[KV-Cache] parity_diff={s['kv_cache_parity_max_diff']:.2e} | "
        f"gqa_mem_ratio={s['kv_cache_gqa_memory_ratio']:.2f}"
    )
    print(
        f"[Mini-GPT Train] loss {s['train_initial_loss']:.3f} -> {s['train_final_loss']:.3f} "
        f"(drop={s['train_loss_drop_ratio']:.1%}) | copy_acc={s['train_copy_accuracy']:.1%} | "
        f"future_peek_diff={s['causal_future_peeking_diff']:.2e}"
    )

    if args.out is not None:
        plot_attention_diagnostics(report, out_path=args.out)
        print(f"Saved diagnostic PNG to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
