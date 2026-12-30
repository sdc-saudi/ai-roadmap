"""Track 03 Level 2 Capstone: Modular PyTorch Architecture, Transfer Learning & ONNX Export Package."""

from .backbones import (
    Conv1dResidualBackbone,
    GRUPackedBackbone,
    RoPEAttentionBackbone,
    TransferModel,
    build_transfer_model,
)
from .dataset import (
    VariableLengthSignalDataset,
    make_domain_loaders,
    pad_signal_collate_fn,
)
from .transfer_and_export import (
    BackboneTransferSummary,
    StrategyMetrics,
    TransferBenchmarkConfig,
    TransferBenchmarkReport,
    run_transfer_benchmark,
)

__all__ = [
    "BackboneTransferSummary",
    "Conv1dResidualBackbone",
    "GRUPackedBackbone",
    "RoPEAttentionBackbone",
    "StrategyMetrics",
    "TransferBenchmarkConfig",
    "TransferBenchmarkReport",
    "TransferModel",
    "VariableLengthSignalDataset",
    "build_transfer_model",
    "make_domain_loaders",
    "pad_signal_collate_fn",
    "run_transfer_benchmark",
]
