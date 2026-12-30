"""Matched-budget PyTorch backbones: Conv1d Residual/ConvNeXt, Packed GRU, and Pre-Norm RMSNorm+RoPE+SDPA Attention."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def _masked_avg_max_pool(features: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
    """Pool (B, C, T) features using pad_mask (B, T) where True indicates valid positions."""
    if pad_mask is None:
        return torch.cat([features.mean(dim=-1), features.amax(dim=-1)], dim=-1)
    mask_f = pad_mask.unsqueeze(1).to(features.dtype)
    avg_pool = (features * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)
    masked_for_max = features.masked_fill(~pad_mask.unsqueeze(1), -1e4)
    max_pool = masked_for_max.amax(dim=-1)
    return torch.cat([avg_pool, max_pool], dim=-1)


class Conv1dResidualBackbone(nn.Module):
    """Conv1d Residual + ConvNeXt-style depthwise/pointwise backbone (~8.4k params)."""

    def __init__(self, in_channels: int = 4, channels: int = 24, embed_dim: int = 32) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        # Lower residual block
        self.res_conv = nn.Conv1d(channels, channels, kernel_size=5, padding=2, bias=False)
        self.res_bn = nn.BatchNorm1d(channels)
        # Upper ConvNeXt-style depthwise + pointwise block (unfrozen during Stage 2)
        self.upper_dw = nn.Conv1d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=False)
        self.upper_bn = nn.BatchNorm1d(channels)
        self.upper_pw1 = nn.Conv1d(channels, channels * 2 + 16, kernel_size=1)
        self.upper_pw2 = nn.Conv1d(channels * 2 + 16, channels, kernel_size=1)
        self.proj = nn.Linear(channels * 2, embed_dim)

    def upper_parameters(self) -> list[nn.Parameter]:
        mods: list[nn.Module] = [self.upper_dw, self.upper_bn, self.upper_pw1, self.upper_pw2, self.proj]
        return [p for m in mods for p in m.parameters()]

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del lengths
        h = self.stem(x)
        h = F.silu(h + self.res_bn(self.res_conv(h)))
        u = self.upper_bn(self.upper_dw(h))
        u = self.upper_pw2(F.silu(self.upper_pw1(u)))
        h = F.silu(h + u)
        pooled = _masked_avg_max_pool(h, pad_mask)
        return self.proj(pooled)


class GRUPackedBackbone(nn.Module):
    """Packed-sequence GRU backbone with masked pooling (~8.0k params)."""

    def __init__(self, in_channels: int = 4, proj_dim: int = 24, hidden_dim: int = 36, embed_dim: int = 32) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.in_proj = nn.Linear(in_channels, proj_dim)
        self.gru = nn.GRU(input_size=proj_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.out_norm = nn.RMSNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, embed_dim)

    def upper_parameters(self) -> list[nn.Parameter]:
        mods: list[nn.Module] = [self.gru, self.out_norm, self.out_proj]
        return [p for m in mods for p in m.parameters()]

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: (B, C, T) -> (B, T, C)
        seq = F.silu(self.in_proj(x.transpose(1, 2)))
        if lengths is not None and not torch.onnx.is_in_onnx_export():
            packed = pack_padded_sequence(seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
            packed_out, _ = self.gru(packed)
            out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=seq.shape[1])
        else:
            out, _ = self.gru(seq)

        out = self.out_norm(out)
        if pad_mask is not None:
            mask_f = pad_mask.unsqueeze(-1).to(out.dtype)
            pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        else:
            pooled = out.mean(dim=1)
        return self.out_proj(pooled)


def _precompute_rope(head_dim: int, max_len: int = 64, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    idx = torch.arange(0, half, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (2.0 * idx / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def _apply_rope_4d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D rotary embeddings to (B, H, T, D) without einops dependency inside backbone."""
    t_len = x.shape[2]
    c = cos[:t_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    s = sin[:t_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot_even = x_even * c - x_odd * s
    rot_odd = x_even * s + x_odd * c
    return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


class RoPEAttentionBackbone(nn.Module):
    """Pre-Norm RMSNorm + RoPE + SDPA Self-Attention + SwiGLU Backbone (~8.4k params)."""

    def __init__(
        self,
        in_channels: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        d_ff: int = 42,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        self.embed_dim = d_model
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.in_proj = nn.Linear(in_channels, d_model)
        self.attn_norm = nn.RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.ffn_norm = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.final_norm = nn.RMSNorm(d_model)

        cos, sin = _precompute_rope(self.head_dim, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def upper_parameters(self) -> list[nn.Parameter]:
        mods: list[nn.Module] = [self.ffn_norm, self.w_gate, self.w_up, self.w_down, self.final_norm]
        return [p for m in mods for p in m.parameters()]

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del lengths
        # x: (B, C, T) -> (B, T, D)
        h = self.in_proj(x.transpose(1, 2))
        b_size, t_len, _ = h.shape
        n_h = self.attn_norm(h)
        q = self.w_q(n_h).view(b_size, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(n_h).view(b_size, t_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(n_h).view(b_size, t_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope_4d(q, self.rope_cos, self.rope_sin)
        k = _apply_rope_4d(k, self.rope_cos, self.rope_sin)

        if pad_mask is not None:
            attn_mask = pad_mask[:, None, None, :].expand(b_size, 1, t_len, t_len)
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            ctx = F.scaled_dot_product_attention(q, k, v)

        merged = ctx.transpose(1, 2).contiguous().view(b_size, t_len, self.d_model)
        h = h + self.w_o(merged)
        ffn_in = self.ffn_norm(h)
        h = h + self.w_down(F.silu(self.w_gate(ffn_in)) * self.w_up(ffn_in))
        h = self.final_norm(h)

        if pad_mask is not None:
            mask_f = pad_mask.unsqueeze(-1).to(h.dtype)
            return (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return h.mean(dim=1)


class TransferModel(nn.Module):
    """Unified wrapper combining any matched-budget backbone with a linear classification head."""

    def __init__(self, arch_name: str, backbone: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.backbone = backbone
        embed_dim = int(backbone.embed_dim)  # type: ignore[arg-type]
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = self.backbone(x, lengths=lengths, pad_mask=pad_mask)
        return self.head(feats)

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_upper_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        upper_fn = self.backbone.upper_parameters  # type: ignore[operator]
        for p in upper_fn():
            p.requires_grad = True

    def set_backbone_bn_eval(self) -> None:
        for mod in self.backbone.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.eval()

    def backbone_param_count(self) -> int:
        return sum(p.numel() for p in self.backbone.parameters())


def build_transfer_model(arch_name: str, num_classes: int) -> TransferModel:
    """Factory creating one of {'conv1d_residual', 'gru_packed', 'rope_attention'} under matched budgets."""
    if arch_name == "conv1d_residual":
        bb: nn.Module = Conv1dResidualBackbone()
    elif arch_name == "gru_packed":
        bb = GRUPackedBackbone()
    elif arch_name == "rope_attention":
        bb = RoPEAttentionBackbone()
    else:
        raise ValueError(f"Unsupported architecture: {arch_name!r}")
    return TransferModel(arch_name=arch_name, backbone=bb, num_classes=num_classes)
