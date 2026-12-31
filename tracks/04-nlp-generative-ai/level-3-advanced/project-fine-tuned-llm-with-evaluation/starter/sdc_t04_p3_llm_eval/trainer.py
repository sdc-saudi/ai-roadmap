"""Stage 2: Offline Assistant-Only (-100) Masked LoRA SFT on Compact Qwen2ForCausalLM."""

from __future__ import annotations

import copy
import hashlib
import os
import random
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from transformers import Qwen2Config, Qwen2ForCausalLM

from .curation import CuratedSample

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning, module="peft")

from peft import LoraConfig, TaskType, get_peft_model  # noqa: E402

torch.set_num_threads(1)

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>", "<usr>", "<asst>")


class LoRATrainingConfig(BaseModel):
    """Deterministic configuration for offline Qwen2ForCausalLM + PEFT LoRA SFT."""

    model_config = ConfigDict(extra="forbid")

    seed: int = Field(default=42, ge=0)
    vocab_size: int = Field(default=320, ge=96, le=2048)
    max_seq_len: int = Field(default=44, ge=24, le=256)
    hidden_size: int = Field(default=32, ge=16, le=128)
    intermediate_size: int = Field(default=64, ge=32, le=256)
    num_hidden_layers: int = Field(default=2, ge=1, le=4)
    num_attention_heads: int = Field(default=4, ge=2, le=8)
    num_key_value_heads: int = Field(default=2, ge=1, le=4)
    lora_rank: int = Field(default=8, ge=2, le=32)
    lora_alpha: int = Field(default=16, ge=4, le=64)
    train_steps: int = Field(default=68, ge=10, le=250)
    learning_rate: float = Field(default=2.2e-2, gt=0.0, le=0.2)


class LoRATrainingSummary(BaseModel):
    """Auditable training, masking, parameter-efficiency, and SafeTensors parity summary."""

    model_config = ConfigDict(extra="forbid")

    device: str
    vocab_size: int
    total_params: int
    trainable_lora_params: int
    trainable_ratio_pct: float
    prompt_masked_tokens_count: int
    assistant_supervised_tokens_count: int
    train_start_loss: float
    train_end_loss: float
    adapter_safetensors_sha256: str
    reload_max_logit_diff: float
    reload_parity_ok: bool


@dataclass
class LoRATrainingArtifacts:
    """In-memory handles to base model, trained LoRA model, tokenizer, and checkpoint path."""

    tokenizer: Tokenizer
    id_to_token: dict[int, str]
    base_model: Qwen2ForCausalLM
    tuned_model: torch.nn.Module
    qwen_config: Qwen2Config
    adapter_path: Path
    loss_history: list[float]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split_words_clean(text: str) -> list[str]:
    # Keep Arabic, Latin, digits, %, and punctuation separated cleanly for reversible decoding
    return re.findall(r"[\u0600-\u06FF]+|[A-Za-z0-9_]+(?:[.%-][A-Za-z0-9_]+)*%?|[.,؟?!:]", text.strip())


def build_deterministic_wordpiece(texts: list[str], vocab_size: int) -> tuple[Tokenizer, dict[int, str]]:
    """Build a deterministic WordPiece tokenizer so Arabic/EN tokens encode & decode cleanly."""
    counts: dict[str, int] = {}
    chars: set[str] = set()
    for t in texts:
        for w in _split_words_clean(t):
            counts[w] = counts.get(w, 0) + 1
            chars.update(w)

    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(vocab) >= vocab_size - len(chars) - 4:
            break
        if w not in vocab:
            vocab[w] = len(vocab)
    for ch in sorted(chars):
        for piece in (ch, f"##{ch}"):
            if piece not in vocab and len(vocab) < vocab_size:
                vocab[piece] = len(vocab)

    tok = Tokenizer(WordPiece(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    id_to_token = {idx: piece for piece, idx in vocab.items()}
    return tok, id_to_token


def encode_text_tokens(tokenizer: Tokenizer, text: str) -> list[int]:
    words = _split_words_clean(text)
    if not words:
        return []
    return list(tokenizer.encode(" ".join(words)).ids)


def decode_token_ids(id_to_token: dict[int, str], token_ids: list[int]) -> str:
    """Reconstruct clean text from WordPiece token IDs, stopping at <eos>."""
    words: list[str] = []
    for tid in token_ids:
        piece = id_to_token.get(tid, "")
        if piece == "<eos>":
            break
        if piece in SPECIAL_TOKENS or not piece:
            continue
        if piece.startswith("##") and words:
            words[-1] += piece[2:]
        else:
            words.append(piece.removeprefix("##"))
    return " ".join(words)


def build_assistant_only_batch(
    samples: list[CuratedSample],
    tokenizer: Tokenizer,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Build padded input_ids, attention_mask, and labels with -100 on all prompt/padding tokens."""
    pad_id = tokenizer.token_to_id("<pad>")
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    usr_id = tokenizer.token_to_id("<usr>")
    asst_id = tokenizer.token_to_id("<asst>")
    assert None not in (pad_id, bos_id, eos_id, usr_id, asst_id)

    all_ids: list[list[int]] = []
    all_masks: list[list[int]] = []
    all_labels: list[list[int]] = []
    masked_prompt_count = 0
    supervised_asst_count = 0

    for sample in samples:
        prompt_ids = [bos_id, usr_id, *encode_text_tokens(tokenizer, sample.prompt), asst_id]
        resp_ids = [*encode_text_tokens(tokenizer, sample.response), eos_id]
        combined = (prompt_ids + resp_ids)[:max_seq_len]
        p_len = min(len(prompt_ids), len(combined))

        # Strictly mask prompt prefix with -100 so loss only trains on assistant tokens
        labels = [-100] * p_len + combined[p_len:]
        masked_prompt_count += p_len
        supervised_asst_count += len(combined) - p_len

        attn = [1] * len(combined)
        pad_len = max_seq_len - len(combined)
        if pad_len > 0:
            combined.extend([pad_id] * pad_len)
            attn.extend([0] * pad_len)
            labels.extend([-100] * pad_len)

        all_ids.append(combined)
        all_masks.append(attn)
        all_labels.append(labels)

    return (
        torch.tensor(all_ids, dtype=torch.long, device=device),
        torch.tensor(all_masks, dtype=torch.long, device=device),
        torch.tensor(all_labels, dtype=torch.long, device=device),
        masked_prompt_count,
        supervised_asst_count,
    )


def train_and_verify_lora_sft(
    curated_samples: list[CuratedSample],
    extra_vocab_texts: list[str],
    artifact_dir: Path,
    config: LoRATrainingConfig | None = None,
) -> tuple[LoRATrainingSummary, LoRATrainingArtifacts]:
    """Train LoRA SFT on compact Qwen2ForCausalLM, save SafeTensors adapter, and verify reload parity."""
    cfg = config or LoRATrainingConfig()
    _set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus_texts = [t for s in curated_samples for t in (s.prompt, s.response, s.evidence)] + extra_vocab_texts
    tokenizer, id_to_token = build_deterministic_wordpiece(corpus_texts, cfg.vocab_size)
    actual_vocab = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("<pad>") or 0
    bos_id = tokenizer.token_to_id("<bos>") or 2
    eos_id = tokenizer.token_to_id("<eos>") or 3

    qwen_cfg = Qwen2Config(
        vocab_size=actual_vocab,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        max_position_embeddings=cfg.max_seq_len + 16,
        bos_token_id=bos_id,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
        tie_word_embeddings=False,
    )

    base_model = Qwen2ForCausalLM(qwen_cfg).to(device)
    # Keep an untouched deep copy of the exact base model for authentic Base-vs-Tuned evaluation
    frozen_base_copy = copy.deepcopy(base_model).to(device)
    frozen_base_copy.eval()

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    trainable_pct = (trainable_params / total_params) * 100.0

    input_ids, attn_mask, labels, masked_cnt, asst_cnt = build_assistant_only_batch(
        curated_samples, tokenizer, cfg.max_seq_len, device=device
    )

    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.train_steps,
        eta_min=cfg.learning_rate * 0.1,
    )

    peft_model.train()
    loss_history: list[float] = []
    for _ in range(cfg.train_steps):
        optimizer.zero_grad(set_to_none=True)
        out = peft_model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        loss_history.append(float(loss.detach().cpu().item()))

    peft_model.eval()

    # Save LoRA adapter weights strictly via SafeTensors (zero pickle!) + SHA-256 digest
    artifact_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = artifact_dir / "lora_adapter.safetensors"
    lora_state = {
        k: v.detach().cpu().contiguous()
        for k, v in peft_model.state_dict().items()
        if "lora_" in k
    }
    save_file(lora_state, str(adapter_path))
    sha256_hex = hashlib.sha256(adapter_path.read_bytes()).hexdigest()

    # Reload into a clean base copy + fresh PEFT wrapper and prove exact logit parity
    reloaded_base = copy.deepcopy(frozen_base_copy).to(device)
    reloaded_peft = get_peft_model(reloaded_base, lora_cfg)
    loaded_tensors = load_file(str(adapter_path))
    reloaded_peft.load_state_dict(loaded_tensors, strict=False)
    reloaded_peft.eval()

    with torch.no_grad():
        probe_ids = input_ids[:2]
        probe_mask = attn_mask[:2]
        orig_logits = peft_model(input_ids=probe_ids, attention_mask=probe_mask).logits
        reloaded_logits = reloaded_peft(input_ids=probe_ids, attention_mask=probe_mask).logits
        max_diff = float((orig_logits - reloaded_logits).abs().max().item())
        parity_ok = bool(torch.allclose(orig_logits, reloaded_logits, atol=1e-5))

    summary = LoRATrainingSummary(
        device=str(device),
        vocab_size=actual_vocab,
        total_params=total_params,
        trainable_lora_params=trainable_params,
        trainable_ratio_pct=round(trainable_pct, 2),
        prompt_masked_tokens_count=masked_cnt,
        assistant_supervised_tokens_count=asst_cnt,
        train_start_loss=round(loss_history[0], 4),
        train_end_loss=round(loss_history[-1], 4),
        adapter_safetensors_sha256=sha256_hex,
        reload_max_logit_diff=round(max_diff, 8),
        reload_parity_ok=parity_ok,
    )
    artifacts = LoRATrainingArtifacts(
        tokenizer=tokenizer,
        id_to_token=id_to_token,
        base_model=frozen_base_copy,
        tuned_model=reloaded_peft,
        qwen_config=qwen_cfg,
        adapter_path=adapter_path,
        loss_history=loss_history,
    )
    return summary, artifacts
