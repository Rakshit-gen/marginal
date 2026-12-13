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
