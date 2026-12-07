#!/usr/bin/env python3
"""Station 04 Example: Smoothed Bigram Language Model and Decoding Strategies."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field


@dataclass
class SmoothedBigramLM:
    """Add-k smoothed bigram language model with decoding strategies."""

    alpha: float = 0.25
    vocab: list[str] = field(default_factory=list)
    bigram_counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    context_totals: Counter[str] = field(default_factory=Counter)

    def fit(self, sentences: list[str]) -> "SmoothedBigramLM":
        vocab_set: set[str] = {"<EOS>"}
        for sent in sentences:
            toks = ["<BOS>"] + sent.lower().split() + ["<EOS>"]
            vocab_set.update(toks[1:])
            for w1, w2 in zip(toks[:-1], toks[1:]):
                self.bigram_counts[w1][w2] += 1
                self.context_totals[w1] += 1
        self.vocab = sorted(vocab_set)
        return self

    def next_token_probs(self, prev_token: str) -> dict[str, float]:
        v_size = len(self.vocab)
        denom = self.context_totals[prev_token] + self.alpha * v_size
        counts = self.bigram_counts[prev_token]
        return {tok: (counts[tok] + self.alpha) / denom for tok in self.vocab}

    def sentence_perplexity(self, sentence: str) -> float:
        toks = ["<BOS>"] + sentence.lower().split() + ["<EOS>"]
        log_sum = 0.0
        for w1, w2 in zip(toks[:-1], toks[1:]):
            probs = self.next_token_probs(w1)
            p = probs.get(w2, self.alpha / (self.context_totals[w1] + self.alpha * len(self.vocab)))
            log_sum += math.log(max(p, 1e-12))
        return round(math.exp(-log_sum / (len(toks) - 1)), 4)


def apply_temperature(probs: dict[str, float], temperature: float) -> dict[str, float]:
    """Rescale probability distribution using temperature (>0)."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = {k: math.log(max(p, 1e-12)) / temperature for k, p in probs.items()}
    max_l = max(logits.values())
    exps = {k: math.exp(v - max_l) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


def top_k_filter(probs: dict[str, float], k: int) -> dict[str, float]:
    top_items = sorted(probs.items(), key=lambda x: x[1], reverse=True)[: max(k, 1)]
    total = sum(v for _, v in top_items)
    return {tok: p / total for tok, p in top_items}


def top_p_filter(probs: dict[str, float], p_threshold: float) -> dict[str, float]:
    sorted_items = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    kept: list[tuple[str, float]] = []
    cum = 0.0
    for tok, prob in sorted_items:
        kept.append((tok, prob))
        cum += prob
        if cum >= p_threshold:
            break
    total = sum(p for _, p in kept)
    return {tok: p / total for tok, p in kept}


def generate_sequence(
    lm: SmoothedBigramLM,
    *,
    mode: str = "greedy",
    temperature: float = 1.0,
    top_k: int = 3,
    top_p: float = 0.85,
    max_len: int = 10,
    seed: int = 42,
) -> list[str]:
    rng = random.Random(seed)
    prev = "<BOS>"
    out: list[str] = []
    for _ in range(max_len):
        probs = lm.next_token_probs(prev)
        if mode == "greedy":
            nxt = max(probs.items(), key=lambda x: x[1])[0]
        else:
            scaled = apply_temperature(probs, temperature)
            if mode == "top_k":
                scaled = top_k_filter(scaled, top_k)
            elif mode == "top_p":
                scaled = top_p_filter(scaled, top_p)
            tokens = list(scaled.keys())
            weights = list(scaled.values())
            nxt = rng.choices(tokens, weights=weights, k=1)[0]
        if nxt == "<EOS>":
            break
        out.append(nxt)
        prev = nxt
    return out


def main() -> int:
    corpus = [
        "نماذج اللغة تتوقع الكلمة التالية بدقة",
        "نماذج اللغة تفهم السياق العربي وتولد النصوص",
        "نماذج التوليد تعتمد على الاحتمالات لاختيار الرموز",
        "language models predict the next token from context",
        "language models sample diverse tokens using temperature and top_p",
    ]

    lm = SmoothedBigramLM(alpha=0.1).fit(corpus)
    in_domain = "نماذج اللغة تتوقع الكلمة التالية"
    out_domain = "سيارة سريعة تطير فوق السحاب"

    ppl_in = lm.sentence_perplexity(in_domain)
    ppl_out = lm.sentence_perplexity(out_domain)
    print(f"Perplexity (in-domain vs out-of-domain): {ppl_in} vs {ppl_out}")

    for mode, temp in [("greedy", 1.0), ("top_k", 0.5), ("top_p", 0.9), ("sample", 1.4)]:
        seq = generate_sequence(lm, mode=mode, temperature=temp, top_k=3, top_p=0.8, seed=42)
        print(f"Mode={mode:<7} T={temp}: {' '.join(seq)}")
    # Self-Check Assertions
    assert ppl_in < ppl_out
    base_probs = lm.next_token_probs("نماذج")
    cold = apply_temperature(base_probs, 0.25)
    hot = apply_temperature(base_probs, 2.0)
    assert max(cold.values()) > max(hot.values())  # Lower T sharpens peak probability

    tk = top_k_filter(base_probs, k=2)
    assert len(tk) == 2 and abs(sum(tk.values()) - 1.0) < 1e-6

    tp = top_p_filter(base_probs, p_threshold=0.7)
    assert 1 <= len(tp) <= len(base_probs) and abs(sum(tp.values()) - 1.0) < 1e-6

    g1 = generate_sequence(lm, mode="greedy")
    g2 = generate_sequence(lm, mode="greedy")
    assert g1 == g2 and len(g1) > 0
    print("Station 04 checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
