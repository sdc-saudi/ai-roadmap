# Model Card — Arabic/English Support Ticket Router (`sdc-ticket-router-v1`)

## 1. Model Identity & Versioning

- **Model / System ID:** `sdc-ticket-router-v1.2.0`
- **Release Date:** `2026-12-19`
- **Owner:** SDC Applied AI Engineering Team
- **Architecture:** Multilingual Sentence Embeddings (`BAAI/bge-m3`, frozen encoder) + L2-regularized Logistic Regression classifier (`scikit-learn==1.5.2`) with deterministic keyword fallback
- **Artifact Checksum (SHA-256):** `sha256:9f4c2b8e1d7a6c5b4f3e2d1c0b9a8f7e6d5c4b3a2f1e0d9c8b7a6f5e4d3c2b1a`
- **Changelog:** `v1.2.0` calibrated abstention threshold from `0.70` to `0.78` and added Arabic diacritic/alef normalization.

## 2. Intended Use

- **Primary Task:** Automatically route incoming Arabic and English developer-community support questions into one of four operational queues (`setup`, `python`, `git`, `data`).
- **Intended Users:** Community triage maintainers and automated helpdesk intake bots running inside controlled internal pipelines.
- **Deployment Mode:** CPU inference microservice (`< 50 ms` p95 latency) with human-in-the-loop fallback whenever confidence `< 0.78`.

## 3. Out-of-Scope Use & Limitations

- **Out-of-Scope:** Must NOT be used for legal, medical, financial, or disciplinary moderation decisions, nor for free-form code generation or security incident classification.
- **Known Limitations:**
  - Short messages under `3` words (`"help"`, `"error"`) trigger high abstention rates and route to human triage.
  - Heavy Gulf/Levantine dialect mixed with unformatted stack traces lowers macro-F1 by `~4.5` percentage points compared to Modern Standard Arabic (`MSA`) and English.
  - Cannot classify tracks introduced after the `2026-11` label taxonomy freeze without retraining and threshold recalibration.

## 4. Training & Evaluation Data Provenance

- **Training Split:** `1,800` anonymized community helpdesk questions collected between `2025-06` and `2026-10` (`55%` Arabic, `35%` English, `10%` mixed AR/EN code-switched).
- **Evaluation Golden Set:** `300` stratified, double-annotated tickets held out strictly by timestamp (`2026-11`) with zero leakage from the training split.
- **Preprocessing & Determinism:** All emails, phone numbers, Saudi IDs, and API tokens are stripped prior to storage; train/validation splits fix `random_state=42`.

## 5. Quantitative Metrics

Evaluated on the `300`-ticket held-out golden benchmark (`random_state=42`, confidence threshold `0.78`):

| Metric | Overall | Arabic (`AR`) | English (`EN`) | Mixed (`AR/EN`) | Target Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro-F1** | `0.91` | `0.89` | `0.94` | `0.88` | `>= 0.88` |
| **Top-1 Accuracy (Covered)** | `0.93` | `0.91` | `0.95` | `0.90` | `>= 0.90` |
| **Abstention Coverage Rate** | `0.87` | `0.85` | `0.91` | `0.84` | `>= 0.80` |
| **p95 Inference Latency (CPU)** | `38 ms` | `40 ms` | `34 ms` | `39 ms` | `<= 100 ms` |

## 6. Safety, Privacy (PDPL) & Bias Risks

- **Privacy & Saudi PDPL Compliance:** Input tickets are PII-redacted before logging; raw user text is never retained beyond `30` days and never transmitted to external third-party LLM APIs during routing.
- **Language & Subgroup Disparity:** Arabic-only accuracy (`0.91`) trails English (`0.95`) by `4.0` percentage points; releases are blocked in CI if the AR-vs-EN Macro-F1 gap exceeds `0.06`.
- **Adversarial & Drift Monitoring:** Weekly evaluation drift checks compare live abstention rate against the `13%` baseline; spikes above `22%` page maintainers for taxonomy review.
