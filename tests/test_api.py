import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from marginal import api
from marginal.models import FEATURES, psi_reference


class Stub:
    """Cashback lifts applications by 0.05; nothing is cancelled."""

    def p_apply(self, X, p, a):
        return np.full(len(X), 0.10 + (0.05 if a == "cashback" else 0.0))

    def p_approve(self, X, p, q):
        return np.full(len(X), 0.2 if q == "lender_a" else 0.6)

    def p_cancel(self, X, p, a):
        return np.zeros(len(X))

    def amount(self, X, p):
        return np.full(len(X), 200_000.0)


def _client(lam=0.0):
    feats = pd.DataFrame({f: [0.0, 0.0] for f in FEATURES})
    feats["days_since_offer"] = np.nan
    feats["user_id"] = [1, 2]
    api.state.clear()
    api.state.update({"models": Stub(), "uplift": None, "lambda": lam, "gate": 0.35, "cooldown": 14.0,
                      "budget_per_user": 20.0, "psi_reference": {"spend_90d": psi_reference(np.linspace(-1, 1, 101))},
                      "features": feats.set_index("user_id"), "recent": {"spend_90d": []}})
    return TestClient(api.app)


def test_offer_and_metrics():
    c = _client()
    r = c.get("/offer/1")
    assert r.status_code == 200
    body = r.json()
    assert body["partner"] != "lender_a"  # gated: predicted approval 0.2 < 0.35
    assert body["expected_profit"] > 0
    assert c.get("/offer/999").status_code == 404
    m = c.get("/metrics").text
    assert "marginal_decisions_total" in m and "marginal_gate_blocked_total" in m


def test_high_lambda_turns_incentives_off():
    assert _client(lam=0.0).get("/offer/2").json()["arm"] == "cashback"
    assert _client(lam=1e6).get("/offer/2").json()["arm"] == "none"


def test_control_loop_learns_declines_and_api_reloads(tmp_path):
    from datetime import datetime, timedelta

    import joblib

    from marginal import control

    feats = pd.DataFrame({f: [0.0] * 40 for f in FEATURES})
    feats["days_since_offer"] = np.nan
    feats["user_id"] = range(40)
    feats["holds_insurance"] = feats["holds_fixed_deposit"] = 1  # leave credit as the best offer
    feats.to_parquet(tmp_path / "score_features.parquet", index=False)
    joblib.dump({"models": Stub(), "uplift": None, "learner": "s", "lambda": 0.0, "gate": 0.35, "cooldown": 14.0,
                 "budget_per_user": 20.0, "psi_reference": {"spend_90d": psi_reference(np.linspace(-1, 1, 101))}},
                tmp_path / "bundle.joblib")
    api.state.clear()
    api.load(tmp_path)
    c = TestClient(api.app)

    first = [c.get(f"/offer/{u}").json() for u in range(40)]
    partner = first[0]["partner"]
    assert first[0]["product"] in ("personal_loan", "credit_card")
    for o in first:  # every credit application is declined
        c.post("/outcome", json={"decision_id": o["decision_id"], "partner": o["partner"], "event": "applied"})
        c.post("/outcome", json={"decision_id": o["decision_id"], "partner": o["partner"], "event": "declined"})

    end = datetime.now() + timedelta(days=60)
    early = control.run(tmp_path, budget_total=1e6, period_end=end, now=datetime.now() + timedelta(days=1))
    assert early["window_users"] == 40  # all inside the 3-day re-solve window
    assert early["approval_scale"][partner] > 0.9  # one day in, few approvals were due: little evidence yet
    res = control.run(tmp_path, budget_total=1e6, period_end=end, now=datetime.now() + timedelta(days=40))
    assert res["decisions"] == 40
    assert res["approval_scale"][partner] < 0.6  # every window closed: 30 / (40 * 0.6 + 30)

    after = c.get("/offer/0").json()
    assert after["partner"] != partner  # its corrected approval is now under the gate
    assert after["lambda"] == res["lambda"]
    assert "marginal_approval_scale" in c.get("/metrics").text
