"""Serving: one offer per request, budget-aware through the shadow price.

    uvicorn marginal.api:app --port 8000

GET /offer/{user_id}   best action by expected profit - lambda * expected spend
GET /health
GET /metrics           Prometheus
POST /outcome          realised approval for a credit offer, for gate monitoring

Features come from the latest gold snapshot (score_features.parquet), loaded
once into memory. MARGINAL_ARTIFACTS points at the folder holding it and
bundle.joblib.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel

from marginal import decide
from marginal.models import psi
from marginal.sim import ACTIONS, CREDIT, NONE_OF

ART = Path(os.environ.get("MARGINAL_ARTIFACTS", Path(__file__).resolve().parent.parent / "artifacts"))

LATENCY = Histogram("marginal_decision_seconds", "Time to score and choose one offer",
                    buckets=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0))
DECISIONS = Counter("marginal_decisions_total", "Offers served", ["product", "arm"])
EXP_SPEND = Counter("marginal_expected_spend_rupees_total", "Expected incentive spend of served offers")
EXP_PROFIT = Counter("marginal_expected_profit_rupees_total", "Expected profit of served offers")
EXP_INC = Counter("marginal_expected_incremental_profit_rupees_total", "Expected profit over the same offer without incentive")
GATE_BLOCKS = Counter("marginal_gate_blocked_total", "Credit actions removed by the approval gate")
PRED_APPROVAL = Counter("marginal_predicted_approvals_total", "Sum of predicted approval on credit offers served", ["partner"])
CREDIT_SERVED = Counter("marginal_credit_offers_total", "Credit offers served", ["partner"])
REAL_APPROVAL = Counter("marginal_realised_approvals_total", "Approvals reported back", ["partner"])
REAL_DECISIONS = Counter("marginal_realised_decisions_total", "Lender decisions reported back", ["partner"])
LAMBDA = Gauge("marginal_lambda", "Shadow price of the incentive budget")
BUDGET = Gauge("marginal_budget_per_decision_rupees", "Incentive budget per decision the lambda was solved for")
PSI = Gauge("marginal_feature_psi", "PSI of recent requests vs training", ["feature"])
UNKNOWN = Counter("marginal_unknown_user_total", "Requests for users with no features")

app = FastAPI(title="marginal")
state: dict = {}


def load(art: Path = ART) -> None:
    b = joblib.load(art / "bundle.joblib")
    feats = pd.read_parquet(art / "score_features.parquet")
    state.update(b)
    state["features"] = feats.set_index("user_id")
    state["recent"] = {c: [] for c in b["psi_reference"]}
    LAMBDA.set(b["lambda"])
    BUDGET.set(b["budget_per_user"])


def _psi_update(row: pd.DataFrame) -> None:
    for c, ref in state["psi_reference"].items():
        buf = state["recent"][c]
        buf.append(float(row[c].iat[0]))
        if len(buf) >= 500:
            PSI.labels(c).set(psi(ref, np.array(buf)))
            buf.clear()


@app.on_event("startup")
def _startup() -> None:
    if not state:
        load()


@app.get("/health")
def health() -> dict:
    return {"ok": bool(state), "users": len(state.get("features", [])), "lambda": state.get("lambda")}


@app.get("/offer/{user_id}")
def offer(user_id: int) -> dict:
    t0 = time.perf_counter()
    if user_id not in state["features"].index:
        UNKNOWN.inc()
        raise HTTPException(404, "unknown user")
    X = state["features"].loc[[user_id]].reset_index()
    sc = decide.score(X, state["models"], state["uplift"], state.get("learner", "dr"), 0.0, state["cooldown"])
    gated = np.array([ACTIONS[k][0] in CREDIT for k in range(len(ACTIONS))]) & (sc.p_approve[0] < state["gate"])
    GATE_BLOCKS.inc(int((gated & np.isfinite(sc.profit[0])).sum()))
    sc.profit[0, gated] = -np.inf
    k = int(decide.choose_online(sc.profit, sc.spend, state["lambda"])[0])
    p, partner, arm = ACTIONS[k]
    profit, spend = float(sc.profit[0, k]), float(sc.spend[0, k])
    inc = profit - float(sc.profit[0, NONE_OF[k]]) if np.isfinite(sc.profit[0, NONE_OF[k]]) else None
    DECISIONS.labels(p, arm).inc()
    EXP_SPEND.inc(spend)
    EXP_PROFIT.inc(max(profit, 0.0))
    if inc is not None:
        EXP_INC.inc(max(inc, 0.0))
    if p in CREDIT:
        CREDIT_SERVED.labels(partner).inc()
        PRED_APPROVAL.labels(partner).inc(float(sc.p_approve[0, k]))
    _psi_update(X)
    LATENCY.observe(time.perf_counter() - t0)
    return {"user_id": user_id, "product": p, "partner": partner, "arm": arm,
            "expected_profit": round(profit, 2), "expected_spend": round(spend, 2),
            "incremental_profit_vs_no_incentive": None if inc is None else round(inc, 2),
            "p_apply": round(float(sc.p_apply[0, k]), 4), "p_approve": round(float(sc.p_approve[0, k]), 4),
            "lambda": state["lambda"]}


class Outcome(BaseModel):
    partner: str
    approved: bool


@app.post("/outcome")
def outcome(o: Outcome) -> dict:
    REAL_DECISIONS.labels(o.partner).inc()
    if o.approved:
        REAL_APPROVAL.labels(o.partner).inc()
    return {"ok": True}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
