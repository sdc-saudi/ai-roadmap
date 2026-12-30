"""Track 03 Level 3 Capstone package: Pre-Norm RMSNorm+SwiGLU PEFT & Knowledge Distillation."""

from .backbone import (
    CompactStudentClassifier,
    DomainBenchmarkSplit,
    PreNormSwiGLUBackbone,
    RMSNormSwiGLUBlock,
    SwiGLUClassifier,
    make_l3_domain_benchmark,
)
from .peft_and_kd import (
    AdapterCheckpointAudit,
    DoRALinear,
    DistillationSummary,
    L3PEFTBenchmarkConfig,
    L3PEFTBenchmarkReport,
    LoRALinear,
    StrategyBenchmarkRow,
    VramProjectionRow,
    compute_scaled_vram_projections,
    run_l3_peft_benchmark,
)

__all__ = [
    "AdapterCheckpointAudit",
    "CompactStudentClassifier",
    "DistillationSummary",
    "DoRALinear",
    "DomainBenchmarkSplit",
    "L3PEFTBenchmarkConfig",
    "L3PEFTBenchmarkReport",
    "LoRALinear",
    "PreNormSwiGLUBackbone",
    "RMSNormSwiGLUBlock",
    "StrategyBenchmarkRow",
    "SwiGLUClassifier",
    "VramProjectionRow",
    "compute_scaled_vram_projections",
    "make_l3_domain_benchmark",
    "run_l3_peft_benchmark",
]
