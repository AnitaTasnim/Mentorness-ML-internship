import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

from conftest import database, line
from retain.artifact import ChurnModel
from retain.campaign import CampaignConfig, plan_campaign
from retain.monitoring import bin_shares, drifted
from retain.training import TrainingConfig, split_cutoffs, train


def test_training_labels_end_before_the_test_period():
    cfg = TrainingConfig()
    cutoffs, test = split_cutoffs(datetime(2026, 1, 1), datetime(2026, 12, 31), cfg)
    assert all(c + timedelta(days=cfg.horizon_days) <= test for c in cutoffs)
    assert cutoffs == sorted(cutoffs)


def test_short_history_is_rejected():
    with pytest.raises(ValueError, match="not enough history"):
        train(database([line("a", 0), line("a", 100)]), TrainingConfig())


def test_model_beats_the_recency_rule(model):
    scores = model.report["test"]
    chosen = scores[model.report["chosen_model"]]
    assert chosen["roc_auc"] > scores["recency_rule"]["roc_auc"]
    assert chosen["roc_auc"] > 0.8


def test_save_and_load(model, tmp_path):
    model.save(tmp_path)
    assert ChurnModel.load(tmp_path).horizon_days == 45
    report = json.loads((tmp_path / "report.json").read_text())
    (tmp_path / "report.json").write_text(json.dumps(report | {"features": ["other"]}))
    with pytest.raises(ValueError, match="different features"):
        ChurnModel.load(tmp_path)


def customers():
    return pd.DataFrame(
        {
            "customer_id": ["small", "big", "safe"],
            "churn_probability": [0.9, 0.5, 0.01],
            "net_spend": [10.0, 5000.0, 5000.0],
            "days_since_first": [100.0, 100.0, 100.0],
        }
    )


def test_plan_puts_value_before_risk():
    plan = plan_campaign(customers(), 60)
    assert plan["customer_id"].tolist() == ["big", "safe"][: len(plan)]
    assert (plan["expected_profit"] > 0).all()


def test_plan_respects_the_budget():
    cfg = CampaignConfig(margin=1, save_rate=1, contact_cost=1, budget=1)
    assert len(plan_campaign(customers(), 60, cfg)) == 1
    with pytest.raises(ValueError, match="contact_cost"):
        CampaignConfig(contact_cost=0)


def test_drift():
    training = pd.Series(range(1000), dtype=float)
    edges = [float(q) for q in training.quantile([0.25, 0.5, 0.75])]
    reference = {"x": {"edges": edges, "shares": bin_shares(training, edges).tolist()}}
    assert drifted(pd.DataFrame({"x": training}), reference) == {}
    assert "x" in drifted(pd.DataFrame({"x": training + 600}), reference)
