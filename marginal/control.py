"""Nightly control job: turn served decisions and landed outcomes into tomorrow's
lambda and per-partner approval scales, using the same estimators the replay
in online.py is graded on.

    python -m marginal.run control --budget-total 2750000 --period-end 2026-12-31

Inputs, written by the API into ARTIFACTS/log/:
  decisions-<host>.jsonl  {decision_id, ts, user_id, action, pred_spend, p_approve}
  outcomes-<host>.jsonl   {decision_id, ts, event: applied|converted|declined, paid}
Output: ARTIFACTS/control.json, which the API reloads when it changes.

Remaining traffic is forecast as the decision rate so far times the time left
in the budget period.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from marginal import decide, online
from marginal.sim import ACTIONS, PARTNERS, PRODUCTS

DAY = 86400.0


def _days(ts) -> np.ndarray:
    """Days since the epoch, whatever datetime resolution pandas parsed to."""
    return ((pd.to_datetime(pd.Series(ts)) - pd.Timestamp(0)).dt.total_seconds() / DAY).to_numpy()


def read_log(art: Path, kind: str) -> pd.DataFrame:
    files = sorted((art / "log").glob(f"{kind}-*.jsonl"))
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def run(art: Path, budget_total: float, period_end: datetime, now: datetime | None = None,
        window_days: float = 3.0, prior: float = 30.0) -> dict:
    now = now or datetime.now()
    bundle = joblib.load(art / "bundle.joblib")
    dec = read_log(art, "decisions")
    if dec.empty:
        raise SystemExit("no decisions logged yet")
    out = read_log(art, "outcomes")
    if out.empty:
        out = pd.DataFrame(columns=["decision_id", "ts", "event", "paid"])
    out = out[pd.to_datetime(out["ts"]) <= now]
    dec = dec[pd.to_datetime(dec["ts"]) <= now].reset_index(drop=True)

    t = _days(dec["ts"])
    t_now = _days([now])[0]
    action = dec["action"].to_numpy(int)
    frac = online._landed(t, t_now, online.DELAY[action])
    ids = dec["decision_id"]
    conv = out[out["event"] == "converted"]
    applied = ids.isin(out["decision_id"]).to_numpy()
    approved = ids.isin(conv["decision_id"]).to_numpy()
    paid = ids.map(conv.groupby("decision_id")["paid"].sum()).fillna(0.0).to_numpy()
    budget_pu = bundle["budget_per_user"]

    c = online.spend_correction(action, dec["pred_spend"].to_numpy(float), paid, approved, frac, prior * budget_pu)
    scale = online.approval_scale(action, applied, approved, approved, dec["p_approve"].to_numpy(float), frac, prior)
    committed = float((c[online.PRODUCT_OF[action]] * dec["pred_spend"].to_numpy(float)).sum())

    elapsed = max(t_now - t.min(), 1.0)
    remaining = len(dec) / elapsed * max(_days([period_end])[0] - t_now, 0.0)
    target = max(budget_total - committed, 0.0) / remaining if remaining > 0 else 0.0

    recent = dec[t >= t_now - window_days]["user_id"].unique()
    feats = pd.read_parquet(art / "score_features.parquet").set_index("user_id")
    X = feats.loc[feats.index.intersection(recent)].reset_index()
    lam = bundle["lambda"]
    if len(X):
        sc = decide.score(X, bundle["models"], bundle["uplift"], bundle["learner"], 0.0, bundle["cooldown"])
        lam = online.resolve_lambda(sc, scale, bundle["gate"], c, target)

    result = {
        "as_of": now.isoformat(), "lambda": float(lam), "target_spend_per_decision": float(target),
        "committed_spend": committed, "budget_total": budget_total, "decisions": len(dec),
        "window_users": len(X),
        "spend_correction": dict(zip(PRODUCTS, map(float, c))),
        "approval_scale": {q: float(scale[ACTIONS.index((p, q, "none"))]) for p in PARTNERS for q, _, _ in PARTNERS[p]},
    }
    tmp = art / "control.json.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(art / "control.json")  # atomic, the API never reads a half-written file
    return result
