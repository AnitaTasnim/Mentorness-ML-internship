from datetime import timedelta

import pandas as pd
import pytest

from conftest import START, database, line
from retain.features import build_features, connect, load_orders, snapshot

CUTOFF = START + timedelta(days=100)


def row(lines, customer="a"):
    return build_features(database(lines), CUTOFF).set_index("customer_id").loc[customer]


def test_values():
    lines = [
        line("a", 20, quantity=2, price=10),
        line("a", 60, price=40),
        line("a", 90, price=6, product="p2"),
        line("a", 90, price=4, product="p3"),
    ]
    a = row(lines)
    assert a["days_since_last"] == 10
    assert a["orders_total"] == 3
    assert (a["orders_30d"], a["orders_90d"]) == (1, 3)
    assert a["spend_total"] == 70
    assert a["typical_gap"] == 35
    assert a["products_total"] == 3


def test_future_orders_do_not_change_features():
    past = [line("a", 20), line("a", 90)]
    future = [line("a", 100, price=999), line("a", 150, quantity=-1), line("b", 120)]
    before = build_features(database(past), CUTOFF)
    after = build_features(database(past + future), CUTOFF)
    pd.testing.assert_frame_equal(before, after)


def test_returns_lower_net_spend_but_are_not_orders():
    a = row([line("a", 80, price=100), line("a", 81, quantity=-1, price=100, order="return")])
    assert a["orders_total"] == 1
    assert a["return_rate"] == 0.5
    assert a["net_spend"] == 0


def test_one_time_buyer_has_no_typical_gap():
    assert pd.isna(row([line("a", 90)])["typical_gap"])


def test_labels_and_inactive_customers():
    lines = [line("stays", 90), line("stays", 110), line("leaves", 90), line("late", 90)]
    lines += [line("late", 131), line("gone", 1)]
    frame = snapshot(database(lines), CUTOFF, horizon_days=30, active_days=60)
    assert dict(zip(frame["customer_id"], frame["churned"], strict=True)) == {
        "late": 1,
        "leaves": 1,
        "stays": 0,
    }


def test_missing_columns_are_reported(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("customer_id,order_id\n1,2\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_orders(connect(), str(path))
