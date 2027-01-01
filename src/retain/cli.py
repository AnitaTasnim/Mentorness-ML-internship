"""Command line: `retain train`, `retain score` and `retain plan`."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from .artifact import ChurnModel
from .campaign import CampaignConfig, plan_campaign
from .features import build_features, connect, last_order_time, load_orders
from .monitoring import drifted
from .training import TrainingConfig, train


def score_orders(
    orders: str, model: ChurnModel, as_of: datetime | None = None
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return scored customers and any drifted features."""
    con = connect()
    load_orders(con, orders)
    # Scoring runs just after the last order unless a date is given.
    cutoff = as_of or last_order_time(con) + pd.Timedelta(seconds=1).to_pytimedelta()
    features = build_features(con, cutoff, model.active_days)
    if features.empty:
        raise ValueError("no active customers at that date")
    features["churn_probability"] = model.probability(features)
    return features, drifted(features, model.report["reference"])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retain", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="train, test on the latest period and save")
    fit.add_argument("--horizon", type=int, default=60, help="days without an order = churned")
    score = commands.add_parser("score", help="write a churn probability per active customer")
    plan = commands.add_parser("plan", help="write who to contact within a budget")
    defaults = CampaignConfig()
    plan.add_argument("--budget", type=float, default=defaults.budget)
    plan.add_argument("--contact-cost", type=float, default=defaults.contact_cost)
    plan.add_argument("--margin", type=float, default=defaults.margin)
    plan.add_argument("--save-rate", type=float, default=defaults.save_rate)
    for command in (fit, score, plan):
        command.add_argument("orders", help="CSV or Parquet file of order lines")
        command.add_argument("--model", type=Path, default=Path("model"))
    for command in (score, plan):
        command.add_argument("--output", required=True, help="CSV file to write")
        command.add_argument("--as-of", type=datetime.fromisoformat, help="date to score at")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "train":
            con = connect()
            load_orders(con, args.orders)
            estimator, report = train(con, TrainingConfig(horizon_days=args.horizon))
            ChurnModel(estimator, report).save(args.model)
            print(json.dumps({k: v for k, v in report.items() if k != "reference"}, indent=2))
            return 0
        model = ChurnModel.load(args.model)
        scored, drift = score_orders(args.orders, model, args.as_of)
        if args.command == "plan":
            cfg = CampaignConfig(args.margin, args.save_rate, args.contact_cost, args.budget)
            result = plan_campaign(scored, model.horizon_days, cfg)
        else:
            result = scored.sort_values("churn_probability", ascending=False)
        result.to_csv(args.output, index=False)
        print(f"wrote {len(result)} customers to {args.output}")
        if drift:
            names = ", ".join(f"{name} ({value:.2f})" for name, value in drift.items())
            print(f"warning: changed since training, consider retraining: {names}", file=sys.stderr)
        return 0
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
