"""Track 04 Level 2 Capstone package: Bilingual NER+CRF, FSM Constrained Generation, BPB/chrF++, and SafeTensors CLI."""

from .artifacts_and_cli import (
    ArtifactIntegrityReport,
    L2CapstoneConfig,
    L2NLPBenchmarkReport,
    load_and_verify_safetensors,
    run_l2_capstone_pipeline,
    save_model_safetensors,
    sha256_file,
)
from .constrained_gen import (
    ConstrainedGenResult,
    FSMConstrainedLogitsProcessor,
    GroundedEntityReport,
    MinPLogitsProcessor,
    compute_arabic_chrf_pp,
    compute_bits_per_byte,
    run_constrained_generation_stage,
)
from .ner_crf import (
    BIO_LABELS,
    ID2LABEL,
    LABEL2ID,
    LinearChainCRF,
    NerCrfStageResult,
    SubwordAlignmentCheck,
    align_word_labels_to_subwords,
    count_illegal_bio_transitions,
    extract_bio_spans,
    run_ner_crf_stage,
)

__all__ = [
    "ArtifactIntegrityReport",
    "BIO_LABELS",
    "ConstrainedGenResult",
    "FSMConstrainedLogitsProcessor",
    "GroundedEntityReport",
    "ID2LABEL",
    "L2CapstoneConfig",
    "L2NLPBenchmarkReport",
    "LABEL2ID",
    "LinearChainCRF",
    "MinPLogitsProcessor",
    "NerCrfStageResult",
    "SubwordAlignmentCheck",
    "align_word_labels_to_subwords",
    "compute_arabic_chrf_pp",
    "compute_bits_per_byte",
    "count_illegal_bio_transitions",
    "extract_bio_spans",
    "load_and_verify_safetensors",
    "run_constrained_generation_stage",
    "run_l2_capstone_pipeline",
    "run_ner_crf_stage",
    "save_model_safetensors",
    "sha256_file",
]
