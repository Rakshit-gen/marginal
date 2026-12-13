"""From model outputs to one offer per user, under an incentive budget.

Profit of showing action a = (product, partner, arm) to a user:

  profit(a) = P(apply|a) * P(approve) * [(1 - P(cancel|a)) * commission - r(a) * incentive]
              - P(apply|a) * (1 - P(approve)) * rejection_penalty

  P(apply|a) = P(apply|none) + uplift(a)  application-level uplift, so
               P(approve) enters exactly once
  r(a)       = share of the incentive actually paid: 1 for cashback, the
               points redemption rate for points (unredeemed points cost nothing)

The incremental profit of the incentive is profit(a) - profit(same offer, none).
The budget caps total expected incentive paid. This is a multiple-choice
knapsack: greedy over each user's upper convex hull of (spend, profit) is the
exact LP optimum, and the last slope taken is the shadow price lambda, which an
online request uses as argmax(profit - lambda * spend). OR-Tools (SCIP for the
integer problem, GLOP for the LP) checks the greedy on a sample.

The approval gate drops credit offers whose predicted approval is below a
threshold. It is a risk control on predictions, not a guarantee: if a lender
tightens, realised approval falls below what the gate assumed, which is why the
serving layer exports predicted-vs-realised approval for monitoring.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from marginal.models import FD_RATE, LOAN_RATE, Models
from marginal.sim import (
    ACTIONS,
    ARMS,
    CASHBACK_FLAT,
    COMMISSION_FLAT,
    CREDIT,
    NONE_OF,
    PARTNERS,
    POINTS_REDEEM,
    POINTS_SHARE,
    PRODUCTS,
    REJECTION_PENALTY,
    REPEATABLE,
)

CC_FEE = {n: c for n, _, c in PARTNERS["credit_card"]}
ARM_SHARE = {"none": 0.0, "points": POINTS_SHARE, "cashback": 1.0}
REDEEM = {"none": 0.0, "points": POINTS_REDEEM, "cashback": 1.0}


@dataclass
class Scores:
    profit: np.ndarray  # (rows, actions); -inf where not allowed
    spend: np.ndarray  # expected incentive paid
    p_apply: np.ndarray | None = None
    p_conv: np.ndarray | None = None
    p_approve: np.ndarray | None = None
    rev: np.ndarray | None = None
    keep: np.ndarray | None = None  # 1 - P(cancel)
    cost: np.ndarray | None = None  # expected incentive paid per conversion
    ok: np.ndarray | None = None  # eligibility before the approval gate

    @property
    def inc_profit(self) -> np.ndarray:
        return self.profit - self.profit[:, NONE_OF]

    @property
    def inc_conv(self) -> np.ndarray:
        return self.p_conv - self.p_conv[:, NONE_OF]


def model_grid(X: pd.DataFrame, models) -> dict:
    """All model outputs score needs. Uses the batched Models.grid when there is
    one, else the per-call methods (any object with p_apply/p_approve/p_cancel/amount)."""
    if hasattr(models, "grid"):
        return models.grid(X)
    g = {("amount", p): models.amount(X, p) for p in ("personal_loan", "fixed_deposit")}
    for p in PRODUCTS:
        for a in ARMS:
            g[("apply", p, a)] = models.p_apply(X, p, a)
            g[("cancel", p, a)] = models.p_cancel(X, p, a)
    for p in CREDIT:
        for q, _, _ in PARTNERS[p]:
            g[("approve", p, q)] = models.p_approve(X, p, q)
    return g


def contract_terms(X: pd.DataFrame, models, g: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Commission and incentive face value per (row, action), from partner
    contracts and predicted ticket sizes."""
    n = len(X)
    g = g or model_grid(X, models)
    ticket, fd = g[("amount", "personal_loan")], g[("amount", "fixed_deposit")]
    rev = np.zeros((n, len(ACTIONS)))
    face = np.zeros_like(rev)
    for k, (p, partner, arm) in enumerate(ACTIONS):
        if p == "personal_loan":
            rev[:, k], cb = ticket * LOAN_RATE[partner], np.minimum(5000.0, 0.008 * ticket)
        elif p == "credit_card":
            rev[:, k], cb = CC_FEE[partner], np.full(n, CASHBACK_FLAT[p])
        elif p == "fixed_deposit":
            rev[:, k], cb = FD_RATE * fd, np.minimum(500.0, 0.001 * fd)
        else:
            rev[:, k], cb = COMMISSION_FLAT[p], np.full(n, CASHBACK_FLAT[p])
        face[:, k] = ARM_SHARE[arm] * cb
    return rev, face


def allowed(X: pd.DataFrame, p_approve: np.ndarray, gate: float, cooldown_days: float) -> np.ndarray:
    """No re-offering held products, no credit offer under the approval gate,
    no paid incentive inside the cooldown after the last offer."""
    ok = np.ones((len(X), len(ACTIONS)), dtype=bool)
    recent = X["days_since_offer"].fillna(1e9).to_numpy() < cooldown_days
    for k, (p, _, arm) in enumerate(ACTIONS):
        if p not in REPEATABLE:
            ok[:, k] &= X[f"holds_{p}"].to_numpy() == 0
        if p in CREDIT:
            ok[:, k] &= p_approve[:, k] >= gate
        if arm != "none":
            ok[:, k] &= ~recent
    return ok


def score(X: pd.DataFrame, models: Models, uplift: dict | None, learner: str = "dr",
          gate: float = 0.0, cooldown_days: float = 0.0) -> Scores:
    """uplift=None takes the arm effect from the response model itself (an S-learner)."""
    X = X.reset_index(drop=True)
    n, K = len(X), len(ACTIONS)
    g = model_grid(X, models)
    rev, face = contract_terms(X, models, g)
    base = {p: g[("apply", p, "none")] for p in PRODUCTS}
    eff = {(p, a): (uplift[(p, learner)].effect(X, a) if uplift else g[("apply", p, a)] - base[p])
           for p in PRODUCTS for a in ARMS[1:]}
    canc = {(p, a): g[("cancel", p, a)] for p in PRODUCTS for a in ARMS}
    appr = {(p, q): g[("approve", p, q)] for p in CREDIT for q, _, _ in PARTNERS[p]}
    p_app, p_ok, keep, red = (np.zeros((n, K)) for _ in range(4))
    for k, (p, q, a) in enumerate(ACTIONS):
        p_app[:, k] = np.clip(base[p] + (eff[(p, a)] if a != "none" else 0.0), 0.0, 1.0)
        p_ok[:, k] = appr[(p, q)] if p in CREDIT else 1.0
        keep[:, k] = 1.0 - canc[(p, a)]
        red[:, k] = REDEEM[a]
    p_conv = p_app * p_ok
    profit = p_conv * (keep * rev - red * face) - p_app * (1 - p_ok) * REJECTION_PENALTY
    spend = p_conv * red * face
    ok = allowed(X, p_ok, gate, cooldown_days)
    return Scores(np.where(ok, profit, -np.inf), spend, p_app, p_conv, p_ok, rev, keep, red * face,
                  allowed(X, p_ok, 0.0, cooldown_days))


def reprice(sc: Scores, approve_scale: np.ndarray, gate: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Profit and spend again with approval multiplied per action column (a partner
    recalibration), and the gate applied to the corrected approval."""
    p_ok = np.clip(sc.p_approve * approve_scale, 0.0, 1.0)
    conv = sc.p_apply * p_ok
    profit = conv * (sc.keep * sc.rev - sc.cost) - sc.p_apply * (1 - p_ok) * REJECTION_PENALTY
    credit = np.array([a[0] in CREDIT for a in ACTIONS])
    ok = sc.ok & ~(credit & (p_ok < gate))
    return np.where(ok, profit, -np.inf), conv * sc.cost, p_ok


# ---------------------------------------------------------------- allocation

def _hull(m: np.ndarray, s: np.ndarray) -> list[int]:
    idx = np.flatnonzero(np.isfinite(m))
    if len(idx) == 0:
        return []
    order = idx[np.lexsort((-m[idx], s[idx]))]
    hull = [order[0]]
    for k in order[1:]:
        if m[k] <= m[hull[-1]]:
            continue
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            if (m[b] - m[a]) * (s[k] - s[a]) <= (m[k] - m[a]) * (s[b] - s[a]):
                hull.pop()
            else:
                break
        hull.append(k)
    return hull


@dataclass
class Allocation:
    choice: np.ndarray
    lam: float
    spend: float
    profit: float


def allocate(profit: np.ndarray, spend: np.ndarray, budget: float) -> Allocation:
    """Greedy on convex-hull segments: exact for the LP relaxation; the one
    fractional user is left on its cheaper option so expected spend never
    exceeds the budget."""
    n = profit.shape[0]
    choice = np.full(n, -1)
    segs = []
    for i in range(n):
        h = _hull(profit[i], spend[i])
        if not h:
            continue
        choice[i] = h[0]
        for a, b in zip(h, h[1:]):
            ds, dm = spend[i, b] - spend[i, a], profit[i, b] - profit[i, a]
            segs.append((np.inf if ds <= 0 else dm / ds, ds, i, b))
    has = choice >= 0
    used = float(spend[np.flatnonzero(has), choice[has]].sum())
    lam = 0.0
    segs.sort(key=lambda z: -z[0])
    for slope, ds, i, b in segs:
        if slope <= 0:
            break
        if used + ds > budget:
            lam = slope
            break
        used += ds
        choice[i] = b
    r = np.flatnonzero(choice >= 0)
    return Allocation(choice, lam, used, float(profit[r, choice[r]].sum()))


def choose_online(profit: np.ndarray, spend: np.ndarray, lam: float) -> np.ndarray:
    return np.argmax(np.where(np.isfinite(profit), profit - lam * spend, -np.inf), axis=1)


def solve_ortools(profit: np.ndarray, spend: np.ndarray, budget: float, integer: bool) -> dict:
    """Exact solve with OR-Tools: SCIP for the 0/1 problem, GLOP for its LP relaxation."""
    from ortools.linear_solver import pywraplp

    solver = pywraplp.Solver.CreateSolver("SCIP" if integer else "GLOP")
    rows, cols = np.nonzero(np.isfinite(profit))
    x = [solver.BoolVar("") if integer else solver.NumVar(0, 1, "") for _ in range(len(rows))]
    by_row: dict[int, list] = {}
    for v, r in zip(x, rows):
        by_row.setdefault(int(r), []).append(v)
    for vs in by_row.values():
        solver.Add(solver.Sum(vs) == 1)
    solver.Add(solver.Sum([float(spend[r, c]) * v for v, r, c in zip(x, rows, cols)]) <= budget)
    solver.Maximize(solver.Sum([float(profit[r, c]) * v for v, r, c in zip(x, rows, cols)]))
    t0 = time.perf_counter()
    status = solver.Solve()
    return {"objective": solver.Objective().Value(), "seconds": time.perf_counter() - t0,
            "optimal": status == pywraplp.Solver.OPTIMAL}


# ------------------------------------------------------- competing strategies

def _spend_until(order, upgrade, spend, choice, budget) -> np.ndarray:
    """Walk users in order, moving each to its upgrade action while budget lasts."""
    choice = choice.copy()
    n = len(choice)
    used = float(spend[np.arange(n), choice].sum())
    for i in order:
        k = upgrade[i]
        if k < 0:
            continue
        extra = spend[i, k] - spend[i, choice[i]]
        if used + extra > budget:
            continue
        used += extra
        choice[i] = k
    return choice


def _arm_variant(choice: np.ndarray, arm: str) -> np.ndarray:
    return np.array([ACTIONS.index((ACTIONS[k][0], ACTIONS[k][1], arm)) for k in choice])


def _best_offer_by_commission(sc: Scores) -> np.ndarray:
    none = np.array([a[2] == "none" for a in ACTIONS])
    val = np.where(np.isfinite(sc.profit) & none, sc.p_conv * sc.rev, -np.inf)
    return np.argmax(val, axis=1)


def _valid(sc: Scores, cand: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(sc.profit[np.arange(len(cand)), cand]), cand, -1)


def policy_random(sc: Scores, budget: float, seed: int = 0) -> np.ndarray:
    """Random eligible offer; a random incentive to random users until the budget is spent."""
    rng = np.random.default_rng(seed)
    n = sc.profit.shape[0]
    none = np.array([a[2] == "none" for a in ACTIONS])
    ok = np.isfinite(sc.profit) & none
    choice = np.array([rng.choice(np.flatnonzero(ok[i])) for i in range(n)])
    arm = rng.choice(["points", "cashback"], size=n)
    up = _valid(sc, np.array([ACTIONS.index((ACTIONS[k][0], ACTIONS[k][1], a)) for k, a in zip(choice, arm)]))
    return _spend_until(rng.permutation(n), up, sc.spend, choice, budget)


def policy_propensity(sc: Scores, budget: float) -> np.ndarray:
    """Highest-commission offer; cashback to the users most likely to convert."""
    n = sc.profit.shape[0]
    choice = _best_offer_by_commission(sc)
    up = _valid(sc, _arm_variant(choice, "cashback"))
    return _spend_until(np.argsort(-sc.p_conv[np.arange(n), choice]), up, sc.spend, choice, budget)


def policy_uplift_conversion(sc: Scores, budget: float) -> np.ndarray:
    """Highest-commission offer; the arm with the largest incremental conversion,
    to the users with the largest incremental conversion."""
    n = sc.profit.shape[0]
    choice = _best_offer_by_commission(sc)
    cands = np.stack([_arm_variant(choice, a) for a in ("points", "cashback")], axis=1)
    rows = np.arange(n)[:, None]
    gain = np.where(np.isfinite(sc.profit[rows, cands]), sc.inc_conv[rows, cands], -np.inf)
    best = cands[np.arange(n), np.argmax(gain, axis=1)]
    g = gain.max(axis=1)
    return _spend_until(np.argsort(-g), np.where(g > 0, best, -1), sc.spend, choice, budget)


def policy_profit_uplift(sc: Scores) -> np.ndarray:
    """Action with the highest expected profit for each user, no budget."""
    return np.argmax(sc.profit, axis=1)


def policy_marginal(sc: Scores, budget: float) -> Allocation:
    """Highest total expected profit subject to the incentive budget."""
    return allocate(sc.profit, sc.spend, budget)
