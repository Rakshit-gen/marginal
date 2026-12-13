# marginal

Decides which offer and which incentive each user of a multi-product finance app should see. It optimises the incremental profit the incentive adds, not conversions, and stays under a fixed incentive budget.

A loan with ₹5,000 cashback that the user would have taken anyway costs ₹5,000 and earns nothing extra. A cashback that gets a cheap card approved for someone who then cancels inside the cooling-off window loses money. Most targeting systems rank by conversion probability, and that sends incentives to exactly those users. marginal estimates what each incentive changes, prices it with commission, approval, cancellation and redemption, and allocates the budget where it buys the most profit.

Everything runs on a simulator with planted truth, so every estimate below is graded against the real answer instead of against another model.

## Quickstart

```
uv venv -p 3.12 && uv pip install -e ".[pipeline,dev]"   # needs Java 17+ for Spark
python -m marginal.run all --users 100000                 # simulate, ingest, features, train, evaluate
uvicorn marginal.api:app --port 8000                      # serve the bundle it wrote to artifacts/
curl localhost:8000/offer/42
pytest -q
```

Kafka path instead of reading parquet: start a broker, then `python -m marginal.run ingest --source kafka --kafka localhost:9092`.

## What it decides with

For user x and action a = (product, partner, incentive arm):

```
profit(a) = P(apply|a) * P(approve) * [(1 - P(cancel|a)) * commission - r(a) * incentive]
            - P(apply|a) * (1 - P(approve)) * rejection_cost

P(apply|a) = P(apply|none) + uplift(a)
```

Uplift is measured on applications, before the lender decides, so approval risk enters once. Multiplying an uplift that already counts approved loans by P(approve) again would count it twice; `tests/test_decide.py::test_approval_counted_once` pins this. r(a) is the share of the incentive actually paid: 1 for cashback, the redemption rate for points.

The incremental profit of an incentive is profit(a) minus profit of the same offer without it. The budget caps total expected incentive paid. That is a multiple-choice knapsack: a greedy pass over each user's convex hull of (spend, profit) solves its LP relaxation, and the last slope it takes is a shadow price λ. Serving then picks argmax(profit − λ·spend) per request with no global solve.

## The simulator

100,000 users, 150 days of history: 3.36M card and UPI transactions, 5.24M app sessions, account-aggregator balances for consenting users, bureau scores (missing for thin files), and two offer impressions per user.

- **Response types**, per user and product: sure things (9.7%) buy anyway, persuadables (40.5%) buy because of the incentive, lost causes (43.2%) never buy, negative responders (6.6%) buy less when offered one.
- **Lenders and issuers** approve on their own risk models. Approval takes up to 30 days to land, so on the label day 2.9% of period-A conversions are still invisible, and the newest rows look like declines.
- **Reward abuse**: 3,007 users apply for every incentive and cancel 92% of incentivised conversions after the cashback is paid.
- **Old targeting rules** generated the logs: cashback mostly to the most active users, top-commission partner 60% of the time. That confounds incentive with engagement. A 10% slice was randomised uniformly.
- **Drift**: in period B one lender tightens approval, personal-loan need rises, gold interest falls, spend grows 30%.
- **Missing data**: 15% of users skipped declared income, 5% of session durations are lost, thin-file users have no bureau score.
- **Loyalty programs**: points engagement driven by activity, and a membership waitlist randomised across no offer, free, ₹49, ₹99 and ₹149 a month.

## Stack

| Layer | Tool | Where |
|---|---|---|
| Event ingestion | Kafka (KRaft) + Spark Structured Streaming | `marginal/stream.py` |
| Lakehouse | Delta Lake, bronze and gold tables | `marginal/pipeline.py` |
| Feature engineering | PySpark, point-in-time joins | `marginal/pipeline.py` |
| Predictive models | LightGBM with isotonic calibration | `marginal/models.py` |
| Causal inference | EconML T-, X- and DR-learners | `marginal/uplift.py` |
| Optimisation | convex-hull greedy, checked with OR-Tools SCIP and GLOP | `marginal/decide.py` |
| Off-policy evaluation | IPS, clipped IPS, SNIPS, DM, DR | `marginal/ope.py` |
| Experiment tracking | MLflow (sqlite store) | `marginal/run.py` |
| Orchestration | Airflow 3 DAG | `dags/marginal_dag.py` |
| Serving | FastAPI + prometheus_client | `marginal/api.py` |
| Deployment | Docker, Kubernetes Deployment, HPA, PDB, CronJob | `Dockerfile`, `k8s/` |
| Monitoring | Prometheus alert rules, Grafana dashboard | `monitoring/` |

Features are built for each impression from events strictly before it; `tests/test_pipeline.py` checks that an event at or after the decision time never leaks in. Training uses period A for 70% of users. Results are reported on the other 30% in period A, and on the same 30% in period B as a temporal holdout that sees the drift.
