import pandas as pd
import pytest
from fastapi.testclient import TestClient

from conftest import line
from retain.api import create_app
from retain.cli import main


@pytest.fixture
def client(model):
    with TestClient(create_app(model)) as c:
        yield c


def body(lines, as_of="2026-04-11T00:00:00"):
    return {
        "as_of": as_of,
        "orders": [x | {"ordered_at": x["ordered_at"].isoformat()} for x in lines],
    }


def test_score_endpoint(client):
    lines = [line("late", d) for d in (0, 7, 14, 21)] + [
        line("regular", d) for d in (70, 80, 90, 98)
    ]
    response = client.post("/v1/score", json=body(lines))
    assert response.status_code == 200
    customers = response.json()["customers"]
    assert [c["customer_id"] for c in customers] == ["late", "regular"]
    assert customers[0]["typical_days_between_orders"] == 7


def test_customer_without_purchases_is_listed(client):
    data = client.post("/v1/score", json=body([line("a", 99), line("b", 99, quantity=-1)])).json()
    assert data["not_scored"] == ["b"]


def test_time_zones_are_respected(client):
    request = body([line("a", 99)], as_of="2026-04-11T06:00:00+06:00")
    assert (
        client.post("/v1/score", json=request).json()["customers"][0]["days_since_last_order"] == 1
    )


@pytest.mark.parametrize("change", [{"unit_price": -1}, {"customer_id": ""}, {"quantity": "x"}])
def test_bad_input(client, change):
    request = body([line("a", 99)])
    request["orders"][0] |= change
    assert client.post("/v1/score", json=request).status_code == 422


def test_cli_end_to_end(shop, tmp_path, capsys):
    orders, folder = str(tmp_path / "orders.csv"), str(tmp_path / "model")
    pd.DataFrame(shop).to_csv(orders, index=False)
    assert main(["train", orders, "--model", folder, "--horizon", "45"]) == 0
    for command in ("score", "plan"):
        output = tmp_path / f"{command}.csv"
        assert main([command, orders, "--model", folder, "--output", str(output)]) == 0
        assert "churn_probability" in pd.read_csv(output).columns
    assert main(["score", "missing.csv", "--model", str(tmp_path), "--output", "x.csv"]) == 1
