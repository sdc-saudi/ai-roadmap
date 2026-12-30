"""Deterministic multi-entity temporal dataset generator with explicit leakage traps."""

from __future__ import annotations

import numpy as np
import pandas as pd

ENTITY_COL = "account_id"
TIME_COL = "event_day"
TARGET_COL = "churned_30d"

NUMERIC_FEATURES: tuple[str, ...] = (
    "monthly_spend_sar",
    "support_tickets_30d",
    "tenure_months",
    "payment_delay_days",
    "utilization_ratio_mnar",
)
HIGH_CARD_CAT_FEATURES: tuple[str, ...] = ("merchant_cluster",)
LOW_CARD_CAT_FEATURES: tuple[str, ...] = ("plan_tier", "billing_channel")
CYCLICAL_HOUR_COL = "event_hour"

SAFE_FEATURES: tuple[str, ...] = (
    *NUMERIC_FEATURES,
    *HIGH_CARD_CAT_FEATURES,
    *LOW_CARD_CAT_FEATURES,
    CYCLICAL_HOUR_COL,
)

POST_EVENT_LEAKY_COLUMNS: tuple[str, ...] = (
    "post_churn_exit_survey_score",
    "post_event_refund_issued",
)


def generate_temporal_entity_dataset(
    n_entities: int = 150,
    periods_per_entity: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic ~1,200-row multi-entity temporal churn dataset.

    Includes:
      - 150 repeated entities across 8 chronological periods (1,200 rows)
      - Missing values including MNAR missingness carrying real churn risk
      - Skewed financial numerics with extreme outliers
      - High-cardinality categorical feature (`merchant_cluster`, 28 clusters)
      - Cyclical event hour in [0, 24) with wraparound midnight risk
      - Two explicit post-event leakage trap columns that MUST be blocked by PredictionPointContract
    """
    rng = np.random.default_rng(seed)

    n_clusters = 28
    cluster_names = np.array([f"CLU-{i:02d}" for i in range(n_clusters)])
    # Real cluster-level churn log-odds signal (some clusters are genuinely riskier)
    cluster_risk_map = {
        name: float(val)
        for name, val in zip(cluster_names, rng.normal(0.0, 0.75, size=n_clusters), strict=True)
    }

    tiers = ("starter", "growth", "enterprise")
    tier_base_spend = {"starter": 65.0, "growth": 240.0, "enterprise": 980.0}
    tier_risk = {"starter": 0.45, "growth": 0.0, "enterprise": -0.55}
    channels = ("card", "invoice", "wallet")

    rows: list[dict[str, object]] = []
    # Assign each entity to one of 3 cohort waves so both temporal & entity-disjoint holdout are rich
    for ent_idx in range(n_entities):
        account_id = f"ACC-{ent_idx:04d}"
        plan_tier = str(rng.choice(tiers, p=[0.48, 0.34, 0.18]))
        billing_channel = str(rng.choice(channels, p=[0.55, 0.25, 0.20]))
        merchant_cluster = str(rng.choice(cluster_names))
        entity_latent_risk = float(rng.normal(0.0, 0.55))
        base_tenure = int(rng.integers(1, 24))

        # Stagger entity start days cleanly across timeline [0..270]
        # First 115 entities span days [1..180]; last 35 entities are strictly future cohorts [205..285]
        # so locked future + unseen-entity test split has strict temporal gap + zero entity overlap.
        if ent_idx < int(n_entities * 0.76):
            start_day = int(rng.integers(1, 110))
            step_days = 10
        else:
            start_day = int(rng.integers(205, 225))
            step_days = 10

        for p in range(periods_per_entity):
            event_day = start_day + p * step_days
            tenure_months = base_tenure + p

            # Skewed spend with ~3% extreme financial outliers
            raw_spend = tier_base_spend[plan_tier] * float(rng.lognormal(mean=0.0, sigma=0.35))
            if rng.random() < 0.03:
                raw_spend *= float(rng.uniform(12.0, 28.0))
            spend_val: float | None = None if rng.random() < 0.07 else round(raw_spend, 2)

            support_tickets = int(rng.poisson(lam=1.8 + 0.5 * (plan_tier == "starter")))
            payment_delay_days = float(max(0.0, rng.exponential(scale=2.6) + (2.5 if billing_channel == "invoice" else 0.0)))
            event_hour = float(rng.uniform(0.0, 24.0))

            # Cyclical risk peaking around midnight (23:00-02:00) and mid-afternoon (14:00)
            midnight_dist = min(event_hour, 24.0 - event_hour)
            hour_risk = 1.25 * float(np.exp(-0.5 * (midnight_dist / 2.2) ** 2)) + 0.65 * float(
                np.exp(-0.5 * ((event_hour - 14.0) / 2.0) ** 2)
            )

            # Latent utilization ratio with MNAR missingness (riskier accounts fail to report utilization)
            util_latent = float(np.clip(rng.beta(2.2, 3.0), 0.02, 0.99))
            spend_eff = raw_spend if spend_val is None else spend_val

            z = (
                -2.65
                + 0.42 * support_tickets
                + 0.24 * payment_delay_days
                - 0.075 * tenure_months
                - 0.28 * np.log1p(spend_eff / 80.0)
                + 1.35 * util_latent
                + cluster_risk_map[merchant_cluster]
                + tier_risk[plan_tier]
                + hour_risk
                + entity_latent_risk
            )
            prob = float(1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0))))
            churned = int(rng.random() < prob)

            # MNAR: churners are much more likely to have missing utilization telemetry
            mnar_drop_prob = 0.52 if churned == 1 else 0.08
            util_observed: float | None = None if rng.random() < mnar_drop_prob else round(util_latent, 4)

            # Explicit POST-EVENT LEAKAGE TRAPS (only exist AFTER churn already occurred!)
            post_exit_survey = round(
                float(np.clip((1.4 if churned == 1 else 4.3) + rng.normal(0.0, 0.35), 1.0, 5.0)),
                2,
            )
            post_refund_issued = int(churned == 1 and rng.random() < 0.92)

            rows.append(
                {
                    ENTITY_COL: account_id,
                    TIME_COL: event_day,
                    "monthly_spend_sar": spend_val,
                    "support_tickets_30d": float(support_tickets),
                    "tenure_months": float(tenure_months),
                    "payment_delay_days": round(payment_delay_days, 2),
                    "utilization_ratio_mnar": util_observed,
                    "merchant_cluster": merchant_cluster,
                    "plan_tier": plan_tier,
                    "billing_channel": billing_channel,
                    CYCLICAL_HOUR_COL: round(event_hour, 3),
                    "post_churn_exit_survey_score": post_exit_survey,
                    "post_event_refund_issued": float(post_refund_issued),
                    TARGET_COL: churned,
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values([TIME_COL, ENTITY_COL], kind="mergesort").reset_index(drop=True)
    return df
