"""Score customers from their raw orders over HTTP."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import AfterValidator, BaseModel, Field

from . import __version__
from .artifact import ChurnModel
from .campaign import expected_spend
from .features import ORDER_COLUMNS, build_features, connect


def _as_utc(value: datetime) -> datetime:
    """Store times as naive UTC, which is how DuckDB compares them here."""
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


Time = Annotated[datetime, AfterValidator(_as_utc)]
Identifier = Annotated[str, Field(min_length=1, max_length=100)]


class OrderLine(BaseModel):
    customer_id: Identifier
    order_id: Identifier
    product_id: Identifier
    ordered_at: Time
    quantity: float = Field(allow_inf_nan=False)
    unit_price: float = Field(ge=0, allow_inf_nan=False)


class ScoreRequest(BaseModel):
    as_of: Time
    orders: list[OrderLine] = Field(min_length=1, max_length=20_000)


class CustomerScore(BaseModel):
    customer_id: str
    churn_probability: float
    days_since_last_order: float
    typical_days_between_orders: float | None
    expected_spend: float


class ScoreResponse(BaseModel):
    horizon_days: int
    customers: list[CustomerScore]
    not_scored: list[str] = Field(description="Customers with no recent purchase")


def create_app(model: ChurnModel | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = model or ChurnModel.load(Path(os.environ.get("RETAIN_MODEL", "model")))
        yield

    app = FastAPI(title="Retain", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, Any]:
        loaded: ChurnModel = app.state.model
        return {
            "status": "ok",
            "version": __version__,
            "model": loaded.report["chosen_model"],
            "trained_to": loaded.report["test_cutoff"],
        }

    @app.post("/v1/score")
    def score(body: ScoreRequest, request: Request) -> ScoreResponse:
        loaded: ChurnModel = request.app.state.model
        orders = pd.DataFrame([o.model_dump() for o in body.orders], columns=list(ORDER_COLUMNS))
        with connect() as con:
            con.register("orders_frame", orders)
            features = build_features(con, body.as_of, loaded.active_days, "orders_frame")
        customers = []
        if not features.empty:
            features["probability"] = loaded.probability(features)
            features["expected"] = expected_spend(features, loaded.horizon_days)
            for row in features.itertuples():
                gap = float(row.typical_gap)
                customers.append(
                    CustomerScore(
                        customer_id=row.customer_id,
                        churn_probability=round(float(row.probability), 4),
                        days_since_last_order=round(float(row.days_since_last), 1),
                        typical_days_between_orders=None if gap != gap else round(gap, 1),
                        expected_spend=round(float(row.expected), 2),
                    )
                )
        scored = {c.customer_id for c in customers}
        return ScoreResponse(
            horizon_days=loaded.horizon_days,
            customers=sorted(customers, key=lambda c: -c.churn_probability),
            not_scored=sorted({o.customer_id for o in body.orders} - scored),
        )

    return app
