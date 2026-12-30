"""Proof-of-Build acceptance tests for Track 03 / Station 08 (Sequence Models)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

torch.set_num_threads(1)


def test_masked_dataloader_collate_and_ignore_index_integrity(sdc_t03_s08_report: dict[str, Any]) -> None:
    mp = sdc_t03_s08_report["masked_loss_proof"]
    assert mp["masked_pad_invariant"] is True
    assert mp["extra_pad_loss_diff"] < 1e-6
    assert mp["extra_pad_grad_max_diff"] < 1e-6

    # Omitting ignore_index=-100 silently corrupts both loss and parameter gradients
    assert mp["unmasked_loss_corruption"] > 0.05
    assert mp["unmasked_grad_l2_corruption"] > 0.1


def test_pack_padded_sequence_exact_invariance_vs_unpacked_corruption(sdc_t03_s08_report: dict[str, Any]) -> None:
    pp = sdc_t03_s08_report["pack_padded_proof"]
    assert pp["exact_packed_invariance"] is True
    assert pp["packed_hn_max_diff"] < 1e-6
    assert pp["packed_valid_out_max_diff"] < 1e-6
    # Naive unpacked GRU hidden state is corrupted when trailing <PAD> length changes
    assert pp["unpacked_hn_max_diff"] > 0.1


def test_bptt_vanishing_gradient_and_delayed_cue_benchmark(sdc_t03_s08_report: dict[str, Any]) -> None:
    bptt = sdc_t03_s08_report["bptt_gradient_flow"]
    cue = sdc_t03_s08_report["delayed_cue_benchmark"]

    # Vanilla nn.RNN suffers exponential BPTT vanishing gradient over T=32
    assert bptt["rnn"]["t0_to_tlast_ratio"] < 1e-8
    assert bptt["gru"]["grad_t0"] > bptt["rnn"]["grad_t0"] * 1e6
    assert bptt["lstm"]["grad_t0"] > bptt["rnn"]["grad_t0"] * 1e6
    assert bptt["selective_ssm"]["grad_t0"] > bptt["rnn"]["grad_t0"] * 1e6

    # GRU, LSTM, and Selective SSM solve the T=32 delayed-cue classification task while vanilla RNN stalls near chance
    assert cue["rnn"]["best_val_acc"] < 0.65
    assert cue["gru"]["best_val_acc"] >= 0.90
    assert cue["lstm"]["best_val_acc"] >= 0.90
    assert cue["selective_ssm"]["best_val_acc"] >= 0.90


def test_selective_ssm_causality_and_stability(sdc_t03_s08_report: dict[str, Any]) -> None:
    ssm = sdc_t03_s08_report["ssm_causality"]
    assert ssm["strictly_causal"] is True
    assert ssm["prefix_max_abs_diff"] < 1e-6
    assert ssm["suffix_max_abs_diff"] > 1e-3


def test_diagnostic_png_export(sdc_t03_s08_mod: Any, sdc_t03_s08_report: dict[str, Any], tmp_path: Path) -> None:
    out_png = tmp_path / "station08_diag.png"
    sdc_t03_s08_mod.plot_sequence_diagnostics(sdc_t03_s08_report, out_path=out_png)
    assert out_png.is_file()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
