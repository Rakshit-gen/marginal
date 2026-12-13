"""Two questions a loyalty team gets asked, answered with the bias made visible.

1. Points. "Users engaged with points hold X% more products than the platform
   average." True, and mostly selection: active users earn points by using the
   app. The raw figure sits next to a doubly robust ATT and the planted truth.
   redeems_90d is left out of the adjustment set on purpose: redeeming happens
   because of the points program, so conditioning on it would absorb the
   effect being measured (a bad control).

2. Membership pricing. A free year shows that free membership changes
   behaviour; it says nothing about who would pay. The waitlist is randomised
   across a no-offer control, a free offer and three monthly fees. Per arm we
   read take-up and incremental profit (commission + fees - value-back,
   against control), and we check whether the people membership moves most
   are the people willing to pay.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from marginal.models import FEATURES, LGB_CLF, LGB_REG
from marginal.sim import FEES, PRICE_ARMS

ADJUST = [f for f in FEATURES if f not in {"redeems_90d", "products_held"} and not f.startswith("holds_")]


def points_analysis(prog: pd.DataFrame, truth: pd.DataFrame, feats: pd.DataFrame, seed: int = 0) -> dict:
    d = prog.merge(feats, on="user_id").merge(truth, on="user_id")
    t = d["points_engaged"].to_numpy().astype(int)
    y = d["products_90d"].to_numpy().astype(float)
    X = d[ADJUST]
    fold = np.random.default_rng(seed).integers(0, 2, len(d))
    mu0, e = np.zeros(len(d)), np.zeros(len(d))
    for k in range(2):
        tr, te = fold != k, fold == k
        mu0[te] = lgb.LGBMRegressor(**LGB_REG, random_state=seed).fit(X[tr & (t == 0)], y[tr & (t == 0)]).predict(X[te])
        e[te] = lgb.LGBMClassifier(**LGB_CLF, random_state=seed).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
    e = np.clip(e, 0.01, 0.99)
    odds = e / (1 - e)
    att_dr = (np.sum(t * (y - mu0)) - np.sum((1 - t) * odds * (y - mu0))) / t.sum()
    att_ipw = y[t == 1].mean() - np.sum((1 - t) * odds * y) / np.sum((1 - t) * odds)
    base = float(d.loc[t == 1, "ppc0"].mean())  # what points users would hold without points
    return {
        "headline_vs_platform_avg": float(y[t == 1].mean() / y.mean() - 1),
        "naive_diff_pct": float(y[t == 1].mean() / y[t == 0].mean() - 1),
        "ipw_att_pct": float(att_ipw / base),
        "dr_att_pct": float(att_dr / base),
        "true_att_pct": float((d["ppc1"] - d["ppc0"])[t == 1].mean() / base),
        "points_users": int(t.sum()),
    }


def _ci(x: np.ndarray, y: np.ndarray) -> list[float]:
    """95% normal interval for mean(x) - mean(y)."""
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    m = x.mean() - y.mean()
    return [float(m - 1.96 * se), float(m + 1.96 * se)]


def membership_analysis(prog: pd.DataFrame, truth: pd.DataFrame, feats: pd.DataFrame, seed: int = 0) -> dict:
    w = prog[prog["waitlist"]].merge(truth, on="user_id").merge(feats, on="user_id").reset_index(drop=True)
    profit = (w["commission_90d"] - w["valueback_90d"] + w["fees_90d"]).to_numpy()
    ctrl = profit[w["price_arm"] == "control"]
    fee_of = {"free": 0.0, **{str(f): float(f) for f in FEES[1:]}}
    arms = []
    for a in PRICE_ARMS[1:]:
        s = (w["price_arm"] == a).to_numpy()
        joins = w[f"joins_{a}"].to_numpy()
        true_profit = np.where(joins, w["comm1"] - w["valueback1"] + 3 * fee_of[a], w["comm0"]) - w["comm0"]
        arms.append({
            "arm": a, "monthly_fee": fee_of[a], "n": int(s.sum()),
            "take_up": float(w.loc[s, "joined"].mean()),
            "incremental_profit_per_offer_90d": float(profit[s].mean() - ctrl.mean()),
            "ci95": _ci(profit[s], ctrl),
            "true_incremental_profit_per_offer_90d": float(true_profit.mean()),
        })
    # power: users per arm to detect each arm vs control at 80% power, alpha 0.05 two-sided,
    # with the observed variances and the planted true effect; and the smallest effect
    # the current sample can detect.
    z = 1.96 + 0.8416
    for r in arms:
        var = profit[(w["price_arm"] == r["arm"]).to_numpy()].var(ddof=1) + ctrl.var(ddof=1)
        eff = r["true_incremental_profit_per_offer_90d"]
        r["min_detectable_effect"] = float(z * np.sqrt(var / r["n"]))
        r["n_per_arm_for_80pct_power"] = int(np.ceil(z**2 * var / eff**2)) if eff else None
    best_est = max(arms, key=lambda r: r["incremental_profit_per_offer_90d"])["arm"]
    best_true = max(arms, key=lambda r: r["true_incremental_profit_per_offer_90d"])["arm"]

    # Who does free membership move, and would they pay? DR-learner on free vs control.
    s = w["price_arm"].isin(["control", "free"]).to_numpy()
    d = w[s].reset_index(drop=True)
    t = (d["price_arm"] == "free").to_numpy().astype(int)
    y = (d["commission_90d"] - d["valueback_90d"]).to_numpy()
    X = d[ADJUST]
    fold = np.random.default_rng(seed).integers(0, 2, len(d))
    phi = np.zeros(len(d))
    for k in range(2):
        tr, te = fold != k, fold == k
        m0 = lgb.LGBMRegressor(**LGB_REG, random_state=seed).fit(X[tr & (t == 0)], y[tr & (t == 0)])
        m1 = lgb.LGBMRegressor(**LGB_REG, random_state=seed).fit(X[tr & (t == 1)], y[tr & (t == 1)])
        mu0, mu1 = m0.predict(X[te]), m1.predict(X[te])
        e = t.mean()
        phi[te] = mu1 - mu0 + t[te] * (y[te] - mu1) / e - (1 - t[te]) * (y[te] - mu0) / (1 - e)
    cate = np.zeros(len(d))
    for k in range(2):
        tr, te = fold != k, fold == k
        cate[te] = lgb.LGBMRegressor(**dict(LGB_REG, min_child_samples=300), random_state=seed).fit(X[tr], phi[tr]).predict(X[te])
    top = cate >= np.quantile(cate, 0.8)
    return {
        "arms": arms,
        "best_arm_estimated": best_est,
        "best_arm_true": best_true,
        "free_vs_control_net_uplift": float(y[t == 1].mean() - y[t == 0].mean()),
        "rank_corr_free_uplift_vs_wtp": float(pd.Series(cate).rank().corr(pd.Series(d["wtp"].to_numpy()).rank())),
        "top20_by_free_uplift_share_wtp_ge_99": float((d.loc[top, "wtp"] >= 99).mean()),
        "all_share_wtp_ge_99": float((d["wtp"] >= 99).mean()),
    }
