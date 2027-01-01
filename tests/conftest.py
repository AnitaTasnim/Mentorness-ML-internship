from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from retain.artifact import ChurnModel
from retain.features import connect
from retain.training import TrainingConfig, train

START = datetime(2026, 1, 1)


def line(customer, day, quantity=1, price=10.0, order=None, product="p1"):
    return {
        "customer_id": customer,
        "order_id": order or f"{customer}-{day}",
        "product_id": product,
        "ordered_at": START + timedelta(days=day),
        "quantity": float(quantity),
        "unit_price": float(price),
    }


def database(lines):
    con = connect()
    frame = pd.DataFrame(lines)
    con.register("frame", frame)
    con.execute("CREATE TABLE orders_raw AS SELECT * FROM frame")
    return con


@pytest.fixture(scope="session")
def shop():
    """A shop where customers buy at a steady pace and some stop for good."""
    rng = np.random.default_rng(0)
    lines = []
    for i in range(400):
        gap = rng.uniform(7, 40)
        end = rng.uniform(60, 365) if i % 2 else 365
        day = rng.uniform(0, 30)
        while day < end:
            lines.append(line(f"c{i}", day, price=rng.uniform(5, 50)))
            day += gap * rng.uniform(0.7, 1.3)
    return lines


@pytest.fixture(scope="session")
def model(shop):
    return ChurnModel(*train(database(shop), TrainingConfig(horizon_days=45)))
