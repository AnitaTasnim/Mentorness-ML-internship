# Retain: churn prediction for online shops

[![CI](https://github.com/AnitaTasnim/Mentorness-ML-internship/actions/workflows/ci.yml/badge.svg)](https://github.com/AnitaTasnim/Mentorness-ML-internship/actions/workflows/ci.yml)

Online shoppers do not cancel a contract. They just stop ordering. Retain reads raw order lines, estimates who will not come back in the next 60 days, and lists who is worth contacting within a budget.

## Main finding: risk alone picks the wrong customers

The customers most likely to leave are mostly small, one-time buyers. Ranking by risk **and** spend finds far more of the money at stake:

| How the top 10% of customers is chosen | Share of churners' expected spend covered |
| --- | --- |
| Highest churn risk | 3% |
| Highest spend | 34% |
| **Risk × spend** | **44%** |

## Results

Tested on 404,909 real order lines from a UK gift retailer ([UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)). The model learned from March to October 2011, then predicted for 2,992 customers from 10 October to 9 December 2011.

| Model | ROC-AUC | Average precision | Brier score |
| --- | --- | --- | --- |
| Days since last order (simple rule) | 0.617 | 0.597 | – |
| **Logistic regression (chosen)** | **0.741** | **0.668** | **0.206** |
| Gradient boosting | 0.735 | 0.664 | 0.209 |

The model was chosen on an earlier period, not on these results. It predicted 50% churn on average and the real rate was 46%, probably because shoppers return before Christmas.

**Speed:** building features for 20 million synthetic order lines (about 963,000 customers) took 5.2 seconds on a 2-core machine.

## Run it

```bash
pip install -e .
retain train orders.parquet
retain plan orders.parquet --budget 500 --contact-cost 1 --output contacts.csv
```

`retain score` writes a probability for every active customer. Orders can be CSV or Parquet, with these columns:

`customer_id, order_id, product_id, ordered_at, quantity, unit_price`

Returns are lines with a negative quantity. To repeat the results above, convert the UCI data (as CSV) with `python scripts/prepare_online_retail.py online-retail.csv orders.parquet`.

### HTTP API

```bash
docker build -t retain .
docker run -p 8000:8000 -v "$PWD/model:/model:ro" retain
```

Send a customer's order lines to `POST /v1/score`. Interactive docs are at `/docs`.

## How it avoids common mistakes

- **No looking ahead.** Features use only orders before the prediction date, and a test fails if later orders change them. All training outcomes end before the test period starts.
- **Same code everywhere.** Training, batch scoring and the API build features with one SQL query.
- **Drift warnings.** Scoring warns when customers no longer look like the training data. It already does so here, because one year of history means "days since first order" keeps growing.

## Limitations

- One small UK shop from 2011. A marketplace such as Daraz needs retraining on its own data, and its results will differ.
- The 10% save rate and 25% margin used by `plan` are placeholders. Set your own.
- The model predicts who will leave, not who an offer will change. Measure that with a randomised control group.
- Nothing here was tested on a cluster or with live traffic.

## Development

```bash
pip install -e ".[dev]"
ruff check . && mypy && pytest
```

## Internship notebooks

`customer_churn.ipynb` and `worldcup2023.ipynb` are my original work from the Mentorness internship (March to April 2024): telecom churn prediction, where logistic regression reached 0.859 ROC-AUC on 1,409 test customers, and a Cricket World Cup 2023 analysis. Retain is a later, separate project.

## Project history

- **April 2024:** internship notebooks on telecom churn and cricket data.
- **January 2027:** Retain, a new e-commerce churn system.
