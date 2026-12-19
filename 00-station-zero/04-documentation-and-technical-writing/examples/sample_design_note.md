# Design Note 001 (ADR) — Choosing Ticket Routing Strategy (Rules vs Embeddings vs LLM)

- **Status:** Accepted
- **Date:** 2026-12-19
- **Owner:** SDC AI Engineering Team

## Context

We receive ~400 Arabic and English community support questions per week and need to route each message into one of four queues (`setup`, `python`, `git`, `data`). Target p95 latency is `< 100 ms` on CPU with deterministic offline testability, predictable monthly cost, and strict Saudi PDPL data-residency compliance (no unredacted user text sent to external LLM APIs).

## Options Considered

1. **Keyword & Regex Rules only:** Fast (`< 5 ms`) and zero compute cost, but fails on Arabic phrasing variations, typos, and mixed AR/EN code-switching (`Macro-F1 = 0.64`).
2. **Multilingual Sentence Embeddings (`bge-m3`) + Logistic Regression:** Fast (`38 ms` p95 on CPU), locally hosted (PDPL-safe), zero per-token API cost, and achieves `Macro-F1 = 0.91` on a `300`-ticket golden benchmark.
3. **Zero-shot External LLM Classifier via API:** High initial accuracy (`~0.93`), but introduces external network latency (`~600 ms`), recurring token billing, external data transfer risk, and non-deterministic drift on silent model updates.

## Decision

Adopt **Option 2 (Local Multilingual Embeddings + Logistic Regression)** with a deterministic keyword fast-path for exact CLI error codes and an explicit abstention threshold (`0.78`) that escalates uncertain tickets to human maintainers. Re-evaluate in `60` days if the misrouting rate exceeds `10%` or AR-vs-EN Macro-F1 disparity exceeds `0.06`.

## Consequences, Trade-offs & Reproducibility

- **Trade-offs:** Requires maintaining a small labeled golden dataset (`300+` tickets) and retraining whenever a new track category is added, in exchange for `15x` lower latency and zero external API dependency.
- **Reproducibility:** Pin exact package versions in `pyproject.toml` + `uv.lock`, record the embedding checkpoint revision, and fix `random_state=42` for all data splits and model training runs.
- **Privacy Guardrails:** Redact emails, phone numbers, and API tokens before persisting evaluation logs.
