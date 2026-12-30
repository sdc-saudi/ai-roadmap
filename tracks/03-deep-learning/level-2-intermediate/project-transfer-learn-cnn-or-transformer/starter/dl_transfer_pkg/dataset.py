"""Variable-length multi-channel signal Dataset and dynamic-padding DataLoader collate_fn."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _inject_motif(seq: np.ndarray, channel: int, pos: int, kind: str, amp: float = 2.6) -> None:
    """Inject localized 6-step waveform motifs into a single signal channel."""
    t = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    if kind == "pos_pulse":
        wave = amp * np.sin(np.pi * t)
    elif kind == "neg_pulse":
        wave = -amp * np.sin(np.pi * t)
    elif kind == "oscillation":
        wave = amp * np.sin(3.0 * np.pi * t)
    else:  # rising_ramp
        wave = amp * (2.0 * t - 1.0)
    seq[channel, pos : pos + 6] += wave


class VariableLengthSignalDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Realistic variable-length 4-channel sequence dataset for source pretraining or scarce target transfer."""

    def __init__(
        self,
        *,
        domain: str,
        n_samples: int,
        min_len: int = 20,
        max_len: int = 32,
        seed: int = 42,
    ) -> None:
        if domain not in ("source", "target"):
            raise ValueError(f"domain must be 'source' or 'target', got {domain!r}")
        self.domain = domain
        self.in_channels = 4
        self.num_classes = 4 if domain == "source" else 3

        rng = np.random.default_rng(seed)
        noise_std = 0.50 if domain == "source" else 1.15
        samples: list[tuple[torch.Tensor, int, int]] = []

        for i in range(n_samples):
            length = int(rng.integers(min_len, max_len + 1))
            seq = rng.normal(0.0, noise_std, size=(self.in_channels, length)).astype(np.float32)
            pos1 = int(rng.integers(2, length - 8))
            pos2 = int(rng.integers(2, length - 8))

            if domain == "source":
                cls = i % 4
                if cls == 0:
                    _inject_motif(seq, 0, pos1, "pos_pulse", amp=2.8)
                    _inject_motif(seq, 2, pos2, "oscillation", amp=2.4)
                elif cls == 1:
                    _inject_motif(seq, 0, pos1, "neg_pulse", amp=2.8)
                    _inject_motif(seq, 2, pos2, "rising_ramp", amp=2.4)
                elif cls == 2:
                    _inject_motif(seq, 1, pos1, "pos_pulse", amp=2.8)
                    _inject_motif(seq, 3, pos2, "rising_ramp", amp=2.4)
                else:
                    _inject_motif(seq, 1, pos1, "neg_pulse", amp=2.8)
                    _inject_motif(seq, 3, pos2, "oscillation", amp=2.4)
            else:
                cls = i % 3
                if cls == 0:
                    _inject_motif(seq, 0, pos1, "pos_pulse", amp=2.6)
                    _inject_motif(seq, 2, pos2, "oscillation", amp=2.3)
                elif cls == 1:
                    _inject_motif(seq, 0, pos1, "neg_pulse", amp=2.6)
                    _inject_motif(seq, 2, pos2, "rising_ramp", amp=2.3)
                else:
                    _inject_motif(seq, 1, pos1, "pos_pulse", amp=2.6)
                    _inject_motif(seq, 3, pos2, "rising_ramp", amp=2.3)

            samples.append((torch.from_numpy(seq), cls, length))

        perm = rng.permutation(n_samples)
        self._samples = [samples[int(idx)] for idx in perm]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        return self._samples[index]


def pad_signal_collate_fn(
    batch: list[tuple[torch.Tensor, int, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamically pad variable-length (C, L) signals to batch max length and emit (x, lengths, pad_mask, labels)."""
    channels = batch[0][0].shape[0]
    max_len = max(item[2] for item in batch)
    batch_size = len(batch)

    padded_x = torch.zeros((batch_size, channels, max_len), dtype=torch.float32)
    lengths = torch.zeros((batch_size,), dtype=torch.long)
    pad_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    labels = torch.zeros((batch_size,), dtype=torch.long)

    for idx, (seq, label, length) in enumerate(batch):
        padded_x[idx, :, :length] = seq
        lengths[idx] = length
        pad_mask[idx, :length] = True
        labels[idx] = label

    return padded_x, lengths, pad_mask, labels


def make_domain_loaders(
    *,
    source_train: int = 200,
    target_train: int = 18,
    target_val: int = 90,
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, DataLoader[Any]]:
    """Build deterministic PyTorch DataLoaders with dynamic padding for source & scarce target domains."""
    src_ds = VariableLengthSignalDataset(domain="source", n_samples=source_train, seed=seed)
    tgt_tr_ds = VariableLengthSignalDataset(domain="target", n_samples=target_train, seed=seed + 11)
    tgt_va_ds = VariableLengthSignalDataset(domain="target", n_samples=target_val, seed=seed + 29)

    g_src = torch.Generator().manual_seed(seed)
    g_tgt = torch.Generator().manual_seed(seed + 1)

    return {
        "source_train": DataLoader(
            src_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=pad_signal_collate_fn,
            generator=g_src,
        ),
        "target_train": DataLoader(
            tgt_tr_ds,
            batch_size=min(batch_size, target_train),
            shuffle=True,
            collate_fn=pad_signal_collate_fn,
            generator=g_tgt,
        ),
        "target_val": DataLoader(
            tgt_va_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=pad_signal_collate_fn,
        ),
    }


from typing import Any  # noqa: E402
