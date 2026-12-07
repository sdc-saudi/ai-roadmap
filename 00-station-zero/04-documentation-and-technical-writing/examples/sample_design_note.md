# Design Note 001 — Choosing Ticket Routing Strategy (Rules vs Embeddings vs LLM)

- **Status:** Accepted
- **Date:** 2026-12-07
- **Owner:** SDC AI Engineering Learner

## Context
We receive ~400 Arabic/English community support questions per week and want to automatically route each message into one of 4 tracks (`Setup`, `Python`, `Git`, `ML`). Target latency is `< 300 ms` per ticket with minimal monthly cost.

## Options Considered
1. **Keyword Rules only:** Fast (`< 5 ms`) and free, but fails on Arabic phrasing variations and typos.
2. **Multilingual Sentence Embeddings + Logistic Regression:** Fast (`~40 ms` CPU), reproducible, zero per-token API cost, easy to evaluate with a 100-ticket benchmark (`89%` accuracy).
3. **Zero-shot LLM Classification via external API:** High initial accuracy, but introduces external API latency (`~600 ms`), recurring cost, and external dependency.

## Decision
Adopt **Option 2 (Embeddings + Lightweight Classifier)** with a keyword fallback for exact command errors, and re-evaluate in 60 days if misrouting exceeds `12%`.

## Reproducibility & Guardrails
- Pin model checkpoint name and `scikit-learn` version in `requirements.txt`.
- Fix `random_state=42` for train/validation splits and log confusion matrix per release.
- Strip PII (emails/phones) before saving evaluation logs.
