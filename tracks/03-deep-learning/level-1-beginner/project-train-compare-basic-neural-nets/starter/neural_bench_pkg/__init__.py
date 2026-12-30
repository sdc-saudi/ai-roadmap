"""Modular PyTorch + SafeTensors Neural Architecture Benchmark Package (Track 03 / Level 1 Capstone)."""

from .dataset import (
    FEATURE_NAMES,
    DatasetBundle,
    NonlinearRingsDataset,
    build_dataloaders,
    make_nonlinear_rings_bundle,
    verify_no_radial_leakage,
)
from .models import (
    LinearBaseline,
    ReLUMLP,
    ResidualSiLUMLP,
    build_model_suite,
    count_trainable_parameters,
)
from .trainer import (
    BenchmarkConfig,
    CheckpointManifestEntry,
    ModelBenchmarkEntry,
    NeuralBenchmarkReport,
    OverfitSanityReport,
    compute_file_sha256,
    overfit_one_batch_check,
    run_neural_benchmark,
    verify_checkpoint_logit_parity,
)

__all__ = [
    "BenchmarkConfig",
    "CheckpointManifestEntry",
    "DatasetBundle",
    "FEATURE_NAMES",
    "LinearBaseline",
    "ModelBenchmarkEntry",
    "NeuralBenchmarkReport",
    "NonlinearRingsDataset",
    "OverfitSanityReport",
    "ReLUMLP",
    "ResidualSiLUMLP",
    "build_dataloaders",
    "build_model_suite",
    "compute_file_sha256",
    "count_trainable_parameters",
    "make_nonlinear_rings_bundle",
    "overfit_one_batch_check",
    "run_neural_benchmark",
    "verify_checkpoint_logit_parity",
    "verify_no_radial_leakage",
]
