"""Train on past snapshots and test on a later one, the way the model will be used."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .campaign import expected_spend
from .features import FEATURES, last_order_time, snapshot
from .monitoring import bin_shares

Scores = NDArray[np.float64]


@dataclass(frozen=True)
class TrainingConfig:
    horizon_days: int = 60
    active_days: int = 180
    step_days: int = 30
    min_history_days: int = 90
    seed: int = 42


def candidates(seed: int) -> dict[str, Any]:
    return {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            FunctionTransformer(np.log1p),
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=2000),
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=150,
            max_leaf_nodes=8,
            min_samples_leaf=40,
            l2_regularization=1.0,
            random_state=seed,
        ),
    }


def metrics(churned: NDArray[Any], score: Scores) -> dict[str, float]:
    """`lift_top10` describes the 10% of customers ranked most at risk."""
    top = _top_tenth(score)
    return {
        "roc_auc": float(roc_auc_score(churned, score)),
        "average_precision": float(average_precision_score(churned, score)),
        "lift_top10": float(churned[top].mean() / churned.mean()),
    }


def value_captured(churned: NDArray[Any], ranking: Scores, value: NDArray[Any]) -> float:
    """Share of churners' expected spend found in the top 10% of a ranking."""
    lost = value * churned
    return float(lost[_top_tenth(ranking)].sum() / lost.sum())


def _top_tenth(score: Scores) -> NDArray[np.int64]:
    return np.argsort(-score, kind="stable")[: max(1, len(score) // 10)]


def calibration(churned: NDArray[Any], probability: Scores) -> dict[str, float]:
    return {
        "brier": float(brier_score_loss(churned, probability)),
        "mean_predicted": float(probability.mean()),
        "actual_rate": float(churned.mean()),
    }


def split_cutoffs(
    first: datetime, last: datetime, cfg: TrainingConfig
) -> tuple[list[datetime], datetime]:
    """Return training cutoffs and the test cutoff.

    Every training label window ends before the test cutoff, so no training row
    contains information from the test period.
    """
    horizon = timedelta(days=cfg.horizon_days)
    test = last - horizon
    cutoffs = []
    current = test - horizon
    while current >= first + timedelta(days=cfg.min_history_days):
        cutoffs.append(current)
        current -= timedelta(days=cfg.step_days)
    if len(cutoffs) < 4:
        raise ValueError("not enough history: provide a longer period or shorten the horizon")
    return sorted(cutoffs), test


def train(con: duckdb.DuckDBPyConnection, cfg: TrainingConfig) -> tuple[Any, dict[str, Any]]:
    """Return the chosen model and a report. Selection never looks at the test snapshot."""
    row = con.execute("SELECT min(ordered_at) FROM orders_raw").fetchone()
    if row is None or row[0] is None:
        raise ValueError("no orders found")
    cutoffs, test_cutoff = split_cutoffs(row[0], last_order_time(con), cfg)
    frames = {c: snapshot(con, c, cfg.horizon_days, cfg.active_days) for c in cutoffs}

    # Choose on the latest training snapshot, using only snapshots whose labels were known by then.
    validation_cutoff = cutoffs[-1]
    known = validation_cutoff - timedelta(days=cfg.horizon_days)
    fit = pd.concat([frames[c] for c in cutoffs if c <= known])
    validation = frames[validation_cutoff]
    losses = {}
    for name, model in candidates(cfg.seed).items():
        model.fit(fit[FEATURES], fit["churned"])
        losses[name] = float(
            log_loss(validation["churned"], model.predict_proba(validation[FEATURES])[:, 1])
        )
    chosen = min(losses, key=lambda name: losses[name])

    everything = pd.concat(frames.values())
    test = snapshot(con, test_cutoff, cfg.horizon_days, cfg.active_days)
    churned = test["churned"].to_numpy()
    value = expected_spend(test, cfg.horizon_days).to_numpy()
    results = {
        "recency_rule": metrics(churned, test["days_since_last"].to_numpy()),
    }
    fitted = {}
    for name, model in candidates(cfg.seed).items():
        fitted[name] = model.fit(everything[FEATURES], everything["churned"])
        probability = model.predict_proba(test[FEATURES])[:, 1]
        results[name] = metrics(churned, probability) | calibration(churned, probability)

    risk = fitted[chosen].predict_proba(test[FEATURES])[:, 1]
    report = {
        "config": asdict(cfg),
        "chosen_model": chosen,
        "validation_log_loss": losses,
        "train_cutoffs": [c.date().isoformat() for c in cutoffs],
        "test_cutoff": test_cutoff.date().isoformat(),
        "train_rows": len(everything),
        "test_customers": len(test),
        "test": results,
        "value_captured_top10": {
            "churn_risk_only": value_captured(churned, risk, value),
            "spend_only": value_captured(churned, value, value),
            "risk_times_spend": value_captured(churned, risk * value, value),
        },
        "reference": {name: _reference(everything[name]) for name in FEATURES},
    }
    return fitted[chosen], report


def _reference(values: pd.Series) -> dict[str, list[float]]:
    edges = [float(q) for q in np.unique(values.dropna().quantile(np.linspace(0.1, 0.9, 9)))]
    return {"edges": edges, "shares": bin_shares(values, edges).tolist()}
