#!/usr/bin/env python3
"""Station 06 Example: Transformer Self-Attention, Causal Masking & Batched NLP Pipeline."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass


def softmax(scores: list[float]) -> list[float]:
    valid = [s for s in scores if s > -1e8]
    max_s = max(valid) if valid else 0.0
    exps = [0.0 if s <= -1e8 else math.exp(s - max_s) for s in scores]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def scaled_dot_product_attention(
    q: list[list[float]],
    k: list[list[float]],
    v: list[list[float]],
    causal: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V."""
    seq_len = len(q)
    d_k = len(q[0])
    scale = math.sqrt(d_k)

    weights: list[list[float]] = []
    for i in range(seq_len):
        raw_scores: list[float] = []
        for j in range(seq_len):
            if causal and j > i:
                raw_scores.append(-1e9)
            else:
                dot = sum(q[i][d] * k[j][d] for d in range(d_k))
                raw_scores.append(dot / scale)
        weights.append(softmax(raw_scores))

    d_v = len(v[0])
    out: list[list[float]] = []
    for i in range(seq_len):
        row = [sum(weights[i][j] * v[j][d] for j in range(seq_len)) for d in range(d_v)]
        out.append(row)
    return out, weights


@dataclass
class TransformerPipeline:
    """Simulated encoder/decoder Transformer NLP pipeline with batching & latency stats."""

    d_model: int = 8
    seed: int = 42

    def _embed_token(self, token: str, pos: int) -> list[float]:
        rng = random.Random(sum(ord(c) * (idx + 1) for idx, c in enumerate(token)) + self.seed)
        base = [rng.uniform(-0.8, 0.8) for _ in range(self.d_model)]
        # Sinusoidal positional signal
        for d in range(self.d_model):
            angle = pos / (10000 ** ((2 * (d // 2)) / self.d_model))
            base[d] += 0.15 * (math.sin(angle) if d % 2 == 0 else math.cos(angle))
        return base

    def run_single(self, text: str, causal: bool = False) -> dict[str, object]:
        tokens = text.lower().split() or ["<pad>"]
        hidden = [self._embed_token(tok, i) for i, tok in enumerate(tokens)]
        contextual, attn_weights = scaled_dot_product_attention(hidden, hidden, hidden, causal=causal)
        # Mean pooling for encoder classification proxy
        pooled = [
            round(sum(contextual[t][d] for t in range(len(tokens))) / len(tokens), 4)
            for d in range(self.d_model)
        ]
        # Sentiment/topic polarity score from pooled projection
        score = round(sum(pooled[:4]) - sum(pooled[4:]), 4)
        label = "positive_tech" if score >= 0 else "analytical"
        return {
            "tokens": tokens,
            "mode": "decoder_causal" if causal else "encoder_bidirectional",
            "label": label,
            "pooled_norm": round(math.sqrt(sum(x * x for x in pooled)), 4),
            "attn_row0": [round(w, 4) for w in attn_weights[0]],
            "attn_last": [round(w, 4) for w in attn_weights[-1]],
        }

    def run_batch(self, texts: list[str], batch_size: int = 4, causal: bool = False) -> dict[str, object]:
        t0 = time.perf_counter()
        # Simulate fixed per-batch scheduling overhead vs single-item calls
        batch_overhead_ms = 0.08
        results: list[dict[str, object]] = []
        batches = 0
        for i in range(0, len(texts), batch_size):
            batches += 1
            time.sleep(batch_overhead_ms / 1000.0)
            for item in texts[i : i + batch_size]:
                results.append(self.run_single(item, causal=causal))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "batch_size": batch_size,
            "num_batches": batches,
            "count": len(results),
            "elapsed_ms": elapsed_ms,
            "results": results,
        }


def main() -> int:
    pipe = TransformerPipeline(d_model=8, seed=42)

    sample = "المعالجة المعتمدة على المحولات تفهم السياق بدقة"
    enc_res = pipe.run_single(sample, causal=False)
    dec_res = pipe.run_single(sample, causal=True)

    print("Encoder first-token attention (bidirectional):", enc_res["attn_row0"])
    print("Decoder first-token attention (causal mask)  :", dec_res["attn_row0"])

    texts = [
        "transformers use self attention over sequence tokens",
        "تساعد خطوط المحولات في تصنيف النصوص وتلخيصها",
        "masked language models inspect left and right context",
        "causal decoders generate one token at a time",
        "batching improves GPU utilization and throughput",
        "padding masks ignore trailing filler tokens",
        "positional encodings inject word order information",
        "encoder decoder pipelines excel at translation",
    ]

    unbatched = pipe.run_batch(texts, batch_size=1)
    batched = pipe.run_batch(texts, batch_size=4)
    print(f"Batch=1 -> {unbatched['num_batches']} calls in {unbatched['elapsed_ms']} ms")
    print(f"Batch=4 -> {batched['num_batches']} calls in {batched['elapsed_ms']} ms")
    # Self-Check Assertions
    assert abs(sum(enc_res["attn_row0"]) - 1.0) < 1e-3
    assert enc_res["attn_row0"][1] > 0.0  # Encoder attends to future tokens
    assert dec_res["attn_row0"][0] == 1.0 and all(w == 0.0 for w in dec_res["attn_row0"][1:])  # Causal mask blocks future!
    assert abs(sum(dec_res["attn_last"]) - 1.0) < 1e-3
    assert batched["count"] == len(texts)
    assert batched["num_batches"] < unbatched["num_batches"]
    print("Station 06 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
