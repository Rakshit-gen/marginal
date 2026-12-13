"""Uplift of incentives on applications, with EconML.

One model per product, treatment in {none, points, cashback}, outcome =
applied. Applications come before the lender's decision, so the decision layer
multiplies this uplift by P(approve) once and only once. Fitting uplift on
approved conversions and then multiplying by P(approve) again would count
approval risk twice; test_decide pins this.

  t      TLearner, LightGBM per arm
  x      XLearner (Kunzel et al. 2019)
  dr     DRLearner (Kennedy 2020), cross-fitted. The nuisance propensity
         model also sees the logged arm probabilities, so it can recover the
         old policy's assignment rule exactly.
  dr_rct DRLearner on the uniformly random slice only: unbiased by design,
         ten times less data.

LightGBM handles the missing values (thin files, skipped income), so
EconML is told to pass NaN through.

Grading uses the planted truth: normalised AUUC is the share of the oracle's
gain over random targeting that a ranking captures (1 = oracle, 0 = random).
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dr import DRLearner
from econml.metalearners import TLearner, XLearner
from sklearn.dummy import DummyClassifier

from marginal.models import FEATURES
from marginal.sim import ARMS

warnings.filterwarnings("ignore", module="econml")
warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")

P = dict(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1,
         colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=4)
W_COLS = ["p_arm_none", "p_arm_points", "p_arm_cashback"]
LEARNERS = ["t", "x", "dr", "dr_rct"]


def _reg(seed):
    return lgb.LGBMRegressor(**P, random_state=seed)


def _clf(seed):
    return lgb.LGBMClassifier(**P, random_state=seed)


class Uplift:
    """Wraps an EconML estimator: effect(X, arm) = P(apply | arm) - P(apply | none)."""

    def __init__(self, est):
        self.est = est

    def effect(self, X: pd.DataFrame, arm: str) -> np.ndarray:
        Xn = X[FEATURES].to_numpy(dtype=float)
        return self.est.effect(Xn, T0=0, T1=ARMS.index(arm)).ravel()


def fit_one(d: pd.DataFrame, learner: str, seed: int = 0) -> Uplift:
    X = d[FEATURES].to_numpy(dtype=float)
    T = d["arm"].map({a: i for i, a in enumerate(ARMS)}).to_numpy()
    Y = d["applied"].to_numpy().astype(float)
    if learner == "t":
        est = TLearner(models=_reg(seed), allow_missing=True)
        est.fit(Y, T, X=X)
    elif learner == "x":
        est = XLearner(models=_reg(seed), propensity_model=_clf(seed), cate_models=_reg(seed), allow_missing=True)
        est.fit(Y, T, X=X)
    elif learner == "dr":
        est = DRLearner(model_propensity=_clf(seed), model_regression=_reg(seed), model_final=_reg(seed),
                        cv=2, min_propensity=0.02, random_state=seed, allow_missing=True)
        est.fit(Y, T, X=X, W=d[W_COLS].to_numpy())
    elif learner == "dr_rct":
        r = d["random_slice"].to_numpy()
        est = DRLearner(model_propensity=DummyClassifier(strategy="prior"), model_regression=_reg(seed),
                        model_final=_reg(seed), cv=2, random_state=seed, allow_missing=True)
        est.fit(Y[r], T[r], X=X[r])
    else:
        raise ValueError(learner)
    return Uplift(est)


def fit_all(train: pd.DataFrame, products, learners=LEARNERS, seed=0) -> dict:
    return {(p, L): fit_one(train[train["product"] == p].reset_index(drop=True), L, seed) for p in products for L in learners}


def auuc_normalised(pred: np.ndarray, true: np.ndarray) -> float:
    def area(order):
        return np.cumsum(true[order]).sum()
    rand = true.sum() * (len(true) + 1) / 2
    best = area(np.argsort(-true))
    return float((area(np.argsort(-pred)) - rand) / (best - rand)) if best != rand else 0.0


def evaluate(learned: dict, test: pd.DataFrame, true_tau: np.ndarray, types: np.ndarray, products) -> dict:
    """true_tau: (rows, products, 2) true apply uplift for points and cashback, aligned with test.
    types: (rows, products) hidden response type names, aligned with test."""
    out = {}
    learners = sorted({k[1] for k in learned})
    for j, p in enumerate(products):
        for a_i, a in enumerate(["points", "cashback"]):
            d = test[(test["product"] == p) & test["arm"].isin(["none", a])]
            idx = d.index.to_numpy()
            t = (d["arm"] == a).to_numpy().astype(int)
            y = d["applied"].to_numpy().astype(float)
            e = (d[f"p_arm_{a}"] / (d[f"p_arm_{a}"] + d["p_arm_none"])).to_numpy()
            truth_all = true_tau[:, j, a_i]
            row = {
                "true_ate": float(truth_all[idx].mean()),
                "naive_ate": float(y[t == 1].mean() - y[t == 0].mean()),
                "ipw_ate": float(np.mean(t * y / e - (1 - t) * y / (1 - e))),
                "rct_diff": float(y[(t == 1) & d["random_slice"].to_numpy()].mean() - y[(t == 0) & d["random_slice"].to_numpy()].mean()),
            }
            # every test row with this product as the offer, regardless of logged arm
            allp = test[test["product"] == p]
            tr = truth_all[allp.index.to_numpy()]
            ty = types[allp.index.to_numpy(), j]
            for L in learners:
                pred = learned[(p, L)].effect(allp, a)
                row[L] = {
                    "ate": float(pred.mean()),
                    "rmse": float(np.sqrt(np.mean((pred - tr) ** 2))),
                    "auuc_norm": auuc_normalised(pred, tr),
                    "mean_pred_by_type": {k: float(pred[ty == k].mean()) for k in ["sure", "persuadable", "lost", "negative"] if (ty == k).any()},
                }
            row["true_by_type"] = {k: float(tr[ty == k].mean()) for k in ["sure", "persuadable", "lost", "negative"] if (ty == k).any()}
            out[f"{p}:{a}"] = row
    return out
