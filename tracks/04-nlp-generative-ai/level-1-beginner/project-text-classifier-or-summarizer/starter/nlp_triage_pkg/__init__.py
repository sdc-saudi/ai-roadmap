"""Track 04 Level 1 Capstone: Bilingual Arabic/English NLP Triage & Classification Package."""

from .dataset_and_norm import (
    INTENT_LABELS,
    SUBGROUPS,
    LeakageAuditResult,
    TriageDatasetBundle,
    TriageSample,
    assert_no_near_duplicate_leakage,
    build_bilingual_triage_corpus,
    make_deduplicated_triage_splits,
    normalize_arabic_for_triage,
)
from .evaluate import (
    CheckListProbeResult,
    NLPTriageReport,
    SubgroupSliceMetric,
    TriageBenchmarkConfig,
    run_triage_evaluation,
)
from .models import (
    BertCheckpointArtifact,
    BertTriageTrainerResult,
    SparseTriageResult,
    compute_file_sha256,
    train_and_eval_offline_bert,
    train_and_eval_sparse_baseline,
    train_local_bpe_tokenizer,
)

__all__ = [
    "INTENT_LABELS",
    "SUBGROUPS",
    "BertCheckpointArtifact",
    "BertTriageTrainerResult",
    "CheckListProbeResult",
    "LeakageAuditResult",
    "NLPTriageReport",
    "SparseTriageResult",
    "SubgroupSliceMetric",
    "TriageBenchmarkConfig",
    "TriageDatasetBundle",
    "TriageSample",
    "assert_no_near_duplicate_leakage",
    "build_bilingual_triage_corpus",
    "compute_file_sha256",
    "make_deduplicated_triage_splits",
    "normalize_arabic_for_triage",
    "run_triage_evaluation",
    "train_and_eval_offline_bert",
    "train_and_eval_sparse_baseline",
    "train_local_bpe_tokenizer",
]
