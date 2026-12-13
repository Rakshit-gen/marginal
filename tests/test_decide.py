import numpy as np
import pandas as pd
import pytest

from marginal import decide
from marginal.sim import ACTIONS, PRODUCTS


def _rand(n=300, k=6, seed=0):
    rng = np.random.default_rng(seed)
    spend = np.abs(rng.normal(20, 15, (n, k)))
    spend[:, 0] = 0.0
    profit = rng.normal(50, 40, (n, k))
    profit[rng.random((n, k)) < 0.15] = -np.inf
    profit[:, 0] = np.abs(rng.normal(50, 40, n))  # one free, allowed action per user
    return profit, spend


@pytest.mark.parametrize("frac", [0.0, 0.1, 0.4, 1.0])
def test_greedy_matches_ortools(frac):
    profit, spend = _rand()
    budget = frac * float(np.where(np.isfinite(profit), spend, 0).max(axis=1).sum())
    g = decide.allocate(profit, spend, budget)
    lp = decide.solve_ortools(profit, spend, budget, integer=False)
    mip = decide.solve_ortools(profit, spend, budget, integer=True)
    assert g.spend <= budget + 1e-6
    assert g.profit <= mip["objective"] + 1e-6 <= lp["objective"] + 1e-5
    # greedy loses at most one user's best-minus-worst on the LP bound
    gap = np.nanmax(np.where(np.isfinite(profit), profit, np.nan), axis=1).max()
    assert lp["objective"] - g.profit <= gap


def test_online_rule_with_lambda_respects_budget():
    profit, spend = _rand(n=2000)
    budget = 0.3 * float(np.where(np.isfinite(profit), spend, 0).max(axis=1).sum())
    al = decide.allocate(profit, spend, budget)
    ch = decide.choose_online(profit, spend, al.lam)
    used = spend[np.arange(len(ch)), ch].sum()
    assert abs(used - budget) / budget < 0.05


def test_approval_counted_once():
    """Uplift is on applications; P(approve) enters profit exactly once."""

    class Fake:
        def p_apply(self, X, p, a):
            return np.full(len(X), 0.10 + (0.05 if a != "none" else 0.0))

        def p_approve(self, X, p, q):
            return np.full(len(X), 0.5)

        def p_cancel(self, X, p, a):
            return np.zeros(len(X))

        def amount(self, X, p):
            return np.full(len(X), 100_000.0)

    X = pd.DataFrame({"days_since_offer": [np.nan], **{f"holds_{p}": [0] for p in PRODUCTS}})
    sc = decide.score(X, Fake(), None)
    k = ACTIONS.index(("credit_card", "issuer_a", "cashback"))
    rev, face = decide.contract_terms(X, Fake())
    expect = 0.15 * 0.5 * (rev[0, k] - face[0, k]) - 0.15 * 0.5 * decide.REJECTION_PENALTY
    assert sc.profit[0, k] == pytest.approx(expect)
    assert sc.inc_conv[0, k] == pytest.approx(0.05 * 0.5)  # not 0.05 * 0.5 * 0.5


def test_gate_blocks_low_approval_credit_only():
    X = pd.DataFrame({"days_since_offer": [np.nan], **{f"holds_{p}": [0] for p in PRODUCTS}})
    p_ok = np.where([a[0] in ("personal_loan", "credit_card") for a in ACTIONS], 0.2, 1.0)[None, :]
    ok = decide.allowed(X, p_ok, gate=0.35, cooldown_days=0)
    for k, (p, _, _) in enumerate(ACTIONS):
        assert ok[0, k] == (p not in ("personal_loan", "credit_card"))


def test_reprice_matches_score_and_gates_on_corrected_approval():
    class Fake:
        def p_apply(self, X, p, a):
            return np.full(len(X), 0.10 + (0.05 if a != "none" else 0.0))

        def p_approve(self, X, p, q):
            return np.full(len(X), 0.5)

        def p_cancel(self, X, p, a):
            return np.full(len(X), 0.1)

        def amount(self, X, p):
            return np.full(len(X), 100_000.0)

    X = pd.DataFrame({"days_since_offer": [np.nan], **{f"holds_{p}": [0] for p in PRODUCTS}})
    sc = decide.score(X, Fake(), None, gate=0.35)
    profit, spend, _ = decide.reprice(sc, np.ones(len(ACTIONS)), gate=0.35)
    np.testing.assert_allclose(profit, sc.profit)
    np.testing.assert_allclose(spend, sc.spend)
    profit, _, _ = decide.reprice(sc, np.full(len(ACTIONS), 0.6), gate=0.35)  # approval 0.3 < gate
    credit = np.array([a[0] in ("personal_loan", "credit_card") for a in ACTIONS])
    assert np.all(np.isinf(profit[0, credit])) and np.all(np.isfinite(profit[0, ~credit]))


def test_pacing_pulls_spend_back_when_predictions_run_low():
    from marginal import online

    rng = np.random.default_rng(0)
    n, K = 6000, len(ACTIONS)
    p_app, p_ok = rng.uniform(0.05, 0.4, (n, K)), np.ones((n, K))
    rev, cost = rng.uniform(100, 3000, (n, K)), rng.uniform(0, 600, (n, K))
    cost[:, decide.NONE_OF] = 0.0
    profit = p_app * (rev - cost)
    sc = decide.Scores(profit, p_app * cost, p_app, p_app, p_ok, rev, np.ones((n, K)), cost, np.ones((n, K), bool))
    truth = {"p_apply": p_app, "p_approve": p_ok, "p_conv": p_app, "redeem": np.ones((n, K)),
             "face": 2.0 * cost, "margin": profit}  # true spend is twice what the model predicts
    budget_pu = 0.1 * float(sc.spend.max(axis=1).mean())
    lam0 = decide.allocate(profit, sc.spend, budget_pu * n).lam
    day = np.sort(rng.uniform(0, 30, n))
    rows = np.arange(n)
    fixed = online.replay(sc, day, truth, rows, budget_pu, lam0, 0.0, pace=False, recalibrate=False)
    paced = online.replay(sc, day, truth, rows, budget_pu, lam0, 0.0, pace=True, recalibrate=False)
    assert fixed["spend_vs_budget"] > 1.3
    assert abs(paced["spend_vs_budget"] - 1) < abs(fixed["spend_vs_budget"] - 1) / 2
