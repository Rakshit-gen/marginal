"""Replay a period of decisions one day at a time, with outcomes that land late.

Serving picks argmax(profit - lambda * spend) per request. A lambda fixed from
last period's batch solve has two problems in production:

  1. Predicted spend on the chosen actions runs high or low (the allocator picks
     what the model is most optimistic about), so realised spend drifts off budget.
  2. A partner can tighten approval. The model keeps predicting the old rate,
     and the gate keeps passing offers that now get declined.

Neither is visible on the day of the decision. Cashback is paid at conversion
and approvals land up to 30 days later. The fixes here use only what has
landed by the end of each day, adjusted for how much of each cohort should have
landed by now (delays are uniform on 1..MAX_DELAY days, known from history):

  spend correction   c_p = landed spend / sum(predicted spend * landed fraction), per product
  approval scale     s_q = landed approvals / sum(applied * predicted approval * landed fraction)

both shrunk toward 1 with a pseudo-count. Pacing re-solves lambda each night:
the exact allocator runs on the last few days of candidates, with spend
corrected by c_p, at the spend per user the remaining budget allows.

Profit and spend are scored with the simulator's true expected values; the
sampled outcomes only feed the controllers, as real feedback would.
"""

from __future__ import annotations

import numpy as np

from marginal import decide
from marginal.sim import ACTIONS, CREDIT, MAX_DELAY, PARTNERS, PRODUCTS

PARTNER_COLS = {q: np.array([a[1] == q for a in ACTIONS]) for p in CREDIT for q, _, _ in PARTNERS[p]}
PRODUCT_OF = np.array([PRODUCTS.index(a[0]) for a in ACTIONS])
DELAY = np.array([MAX_DELAY[a[0]] for a in ACTIONS], float)


def _landed(t: np.ndarray, now: float, max_delay: np.ndarray) -> np.ndarray:
    """Share of outcomes decided at time t that have landed by now."""
    return np.clip(np.floor(now - t), 0, max_delay) / max_delay


def replay(sc: decide.Scores, day: np.ndarray, truth: dict, rows: np.ndarray, budget_pu: float, lam0: float,
           gate: float, pace: bool, recalibrate: bool, cut: tuple[float, float] | None = None,
           window_days: float = 3.0, prior: float = 30.0, seed: int = 0) -> dict:
    """cut=(day, factor) multiplies the per-user budget from that day on, the
    case a lambda fixed in advance cannot follow. The budget plan and traffic
    volume are known in advance; outcomes are not."""
    rng = np.random.default_rng(seed)
    n = len(day)
    allot = np.full(n, budget_pu) * (np.where(day >= cut[0], cut[1], 1.0) if cut else 1.0)
    lam = lam0
    scale = np.ones(len(ACTIONS))
    choice = np.full(n, -1)
    pred_spend, p_ok_used = np.zeros(n), np.zeros(n)
    applied, approved = np.zeros(n, bool), np.zeros(n, bool)
    land = np.full(n, np.inf)
    paid = np.zeros(n)
    lams = []
    for d in np.unique(np.floor(day)):
        idx = np.flatnonzero(np.floor(day) == d)
        profit, spend, p_ok = decide.reprice(_sub(sc, idx), scale, gate)
        ch = decide.choose_online(profit, spend, lam)
        r = rows[idx]
        choice[idx] = ch
        pred_spend[idx] = spend[np.arange(len(idx)), ch]
        p_ok_used[idx] = sc.p_approve[idx, ch]  # raw model prediction, before the scale
        applied[idx] = rng.random(len(idx)) < truth["p_apply"][r, ch]
        approved[idx] = applied[idx] & (rng.random(len(idx)) < truth["p_approve"][r, ch])
        land[idx] = day[idx] + np.ceil(rng.random(len(idx)) * DELAY[ch])
        paid[idx] = np.where(approved[idx], truth["redeem"][r, ch] * truth["face"][r, ch], 0.0)

        now = d + 1
        seen = np.flatnonzero(choice >= 0)
        frac = _landed(day[seen], now, DELAY[choice[seen]])
        hit = land[seen] <= now
        if pace and len(seen) < n:
            # spend correction per product: short-delay products land first and would skew a pooled ratio
            k = prior * budget_pu
            prod = PRODUCT_OF[choice[seen]]
            c = np.ones(len(PRODUCTS))
            for j in range(len(PRODUCTS)):
                m = prod == j
                c[j] = (paid[seen][m & hit].sum() + k) / ((pred_spend[seen][m] * frac[m]).sum() + k)
            committed = (c[prod] * pred_spend[seen]).sum()
            rest = np.flatnonzero(choice < 0)
            nxt = rest[np.floor(day[rest]) == np.floor(day[rest]).min()]
            target = allot[nxt].mean() * max(allot.sum() - committed, 0.0) / allot[rest].sum()
            # re-solve the exact allocation on recent candidates, at the target spend per user
            win = seen[day[seen] >= now - window_days]
            pw, sw, _ = decide.reprice(_sub(sc, win), scale, gate)
            lam = decide.allocate(pw, sw * c[PRODUCT_OF], target * len(win)).lam
        if recalibrate:
            for cols in PARTNER_COLS.values():
                m = cols[choice[seen]] & applied[seen]
                expect = (p_ok_used[seen][m] * frac[m]).sum()
                scale[cols] = (approved[seen][m & hit].sum() + prior) / (expect + prior)
        lams.append(float(lam))

    k = choice
    t_spend = truth["p_conv"][rows, k] * truth["redeem"][rows, k] * truth["face"][rows, k]
    mon = {}
    for q, cols in PARTNER_COLS.items():
        m = cols[k]
        if m.sum() >= 20:
            mon[q] = {"offers": int(m.sum()), "predicted_approval": float((sc.p_approve[m, k[m]] * scale[k[m]]).mean()),
                      "true_approval": float(truth["p_approve"][rows[m], k[m]].mean()), "scale": float(scale[cols][0])}
    return {
        "net_profit_per_user": float(truth["margin"][rows, k].mean()),
        "incentive_spend_per_user": float(t_spend.mean()),
        "spend_vs_budget": float(t_spend.sum() / allot.sum()),
        "declines_per_1k": float(np.mean(truth["p_apply"][rows, k] - truth["p_conv"][rows, k]) * 1000),
        "lambda_start": lam0, "lambda_end": lams[-1], "lambda_range": [min(lams), max(lams)],
        "approval_by_partner": mon,
    }


def _sub(sc: decide.Scores, idx: np.ndarray) -> decide.Scores:
    return decide.Scores(*(None if v is None else v[idx] for v in
                           (sc.profit, sc.spend, sc.p_apply, sc.p_conv, sc.p_approve, sc.rev, sc.keep, sc.cost, sc.ok)))
