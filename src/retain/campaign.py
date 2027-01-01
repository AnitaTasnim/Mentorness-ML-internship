"""Turn churn probabilities into a contact list with a budget."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CampaignConfig:
    """Business assumptions. Replace them with figures from your own campaigns."""

    margin: float = 0.25  # profit share of each sale
    save_rate: float = 0.10  # share of contacted churners who stay because of the offer
    contact_cost: float = 1.0
    budget: float = 500.0

    def __post_init__(self) -> None:
        if not (0 < self.margin <= 1 and 0 < self.save_rate <= 1):
            raise ValueError("margin and save_rate must be above 0 and at most 1")
        if self.contact_cost <= 0 or self.budget < 0:
            raise ValueError("contact_cost must be positive and budget must not be negative")


def expected_spend(features: pd.DataFrame, horizon_days: int) -> pd.Series:
    """Past daily spend, after returns, carried over the horizon.

    New customers count as at least 30 days old, so one first order is not overstated.
    """
    return features["net_spend"] / features["days_since_first"].clip(lower=30) * horizon_days


def plan_campaign(
    scored: pd.DataFrame, horizon_days: int, cfg: CampaignConfig | None = None
) -> pd.DataFrame:
    """Rank by expected profit and keep profitable contacts that fit the budget.

    Needs the feature columns plus `churn_probability`.
    """
    cfg = cfg or CampaignConfig()
    plan = scored.copy()
    plan["expected_spend"] = expected_spend(plan, horizon_days)
    plan["expected_profit"] = (
        plan["churn_probability"] * plan["expected_spend"] * cfg.save_rate * cfg.margin
        - cfg.contact_cost
    )
    plan = plan[plan["expected_profit"] > 0].sort_values("expected_profit", ascending=False)
    plan = plan.head(int(np.floor(cfg.budget / cfg.contact_cost + 1e-9)))
    return plan[["customer_id", "churn_probability", "expected_spend", "expected_profit"]]
