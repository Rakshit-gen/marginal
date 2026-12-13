"""Daily retrain (Kafka -> bronze -> gold features -> models -> evaluation and bundle),
and a separate nightly control run for pacing and approval feedback.

Each task shells out to the project's own interpreter (MARGINAL_PYTHON), so
Airflow and the Spark / EconML stack keep separate dependency sets. The
evaluate task fails the run if the chosen policy does not beat the logged
rules on the holdout, so a bad model never reaches the serving bundle.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

ROOT = os.environ.get("MARGINAL_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = os.environ.get("MARGINAL_PYTHON", os.path.join(ROOT, ".venv", "bin", "python"))
DATA = os.environ.get("MARGINAL_DATA", os.path.join(ROOT, "data"))
OUT = os.environ.get("MARGINAL_OUT", os.path.join(ROOT, "reports"))
USERS = os.environ.get("MARGINAL_USERS", "100000")
SOURCE = os.environ.get("MARGINAL_SOURCE", "parquet")
BUDGET_TOTAL = os.environ.get("MARGINAL_BUDGET_TOTAL", "2750000")
PERIOD_END = os.environ.get("MARGINAL_PERIOD_END", "2026-12-31")


def stage(name: str, extra: str = "") -> str:
    return f"cd {ROOT} && {PY} -m marginal.run {name} --users {USERS} --data {DATA} {extra}"


GUARD = (
    f"{PY} -c \"import json,sys; r=json.load(open('{OUT}/results.json'))['policies']['period_B_temporal'];"
    " sys.exit(0 if r['marginal']['net_profit_per_user'] > r['logged_rules']['net_profit_per_user'] else 1)\""
)

with DAG(
    dag_id="marginal_retrain",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["marginal"],
) as dag:
    simulate = BashOperator(task_id="simulate", bash_command=stage("simulate"))
    ingest = BashOperator(task_id="ingest", bash_command=stage("ingest", f"--source {SOURCE}"))
    features = BashOperator(task_id="features", bash_command=stage("features"))
    train = BashOperator(task_id="train", bash_command=stage("train"))
    evaluate = BashOperator(task_id="evaluate", bash_command=stage("evaluate", f"--out {OUT}"))
    guard = BashOperator(task_id="beats_logged_rules", bash_command=GUARD)

    simulate >> ingest >> features >> train >> evaluate >> guard

# Pacing and approval feedback: reads the API's decision and outcome logs and
# writes control.json, which serving reloads. Kept apart from retraining so a
# failed retrain never stops the budget from being paced.
with DAG(
    dag_id="marginal_control",
    schedule="0 0 * * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["marginal"],
) as control_dag:
    BashOperator(task_id="control", bash_command=stage("control", f"--budget-total {BUDGET_TOTAL} --period-end {PERIOD_END}"))
