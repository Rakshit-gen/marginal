"""Component models, trained on period-A logs as they looked on the label day.

  response   P(apply | x, product, arm)       applications are seen at once
  approval   P(approved | applied, x, partner) per credit product
  cancel     P(cancelled | converted, x, product, arm), catches reward abuse
  ticket     expected loan ticket and FD amount, to price commission

Disbursals arrive up to 30 days after the application, so on the label day the
newest rows look like declines that are really still pending. Approval and
cancel models only train on rows whose outcome window had closed; the naive
version, which trusts every row, is measured beside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from marginal.sim import ARMS, CREDIT, MAX_DELAY, PARTNERS, PRODUCTS

# Built by pipeline.build_features; kept here so serving never imports Spark.
FEATURES = [
    "city_tier", "age", "salaried", "declared_income", "income_proxy", "install_age_days", "device_accounts",
    "txn_cnt_30d", "txn_cnt_90d", "spend_90d", "failed_rate_90d", "gold_share_90d", "bills_share_90d",
    "has_emi_90d", "days_since_txn", "sessions_30d", "sessions_90d", "redeems_90d", "session_dur_avg",
    "days_since_session", "balance_last", "balance_min", "balance_avg", "aa_consent", "bureau_score",
    "thin_file", "balance_to_income", "spend_to_income", "days_since_offer", "offers_seen",
    "rejections_seen", "products_held",
] + [f"holds_{p}" for p in PRODUCTS]
HISTORY = [f"hist_{k}_{p}" for p in PRODUCTS for k in ("offers", "applied", "inc_offers", "inc_applied")]
FEATURES += HISTORY + ["hist_inc_apply_rate", "hist_none_apply_rate"]  # rates stay NaN with no history
APPLY_LAG_DAYS = 2  # an application is visible in the log this long after the offer

COOLING_OFF = 15  # days after conversion in which a cancellation can happen
LGB_CLF = dict(n_estimators=250, learning_rate=0.05, num_leaves=15, min_child_samples=80, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=4)
LGB_REG = dict(LGB_CLF, objective="regression")
LOAN_RATE = {n: c for n, _, c in PARTNERS["personal_loan"]}
FD_RATE = 0.005


def observed(df: pd.DataFrame, label_day: float) -> pd.DataFrame:
    """Add what was knowable on label_day, plus maturity flags."""
    d = df.copy()
    day = _imp_day(d)
    max_delay = d["product"].map(MAX_DELAY)
    d["approved_obs"] = d["approved"] & d["seen_by_label_day"]
    d["approval_mature"] = day + max_delay <= label_day
    d["cancel_mature"] = d["conversion_day"] + COOLING_OFF <= label_day
    d["cancelled_obs"] = d["cancelled"] & d["cancel_mature"]
    return d


def _imp_day(d: pd.DataFrame) -> pd.Series:
    from marginal.sim import Config

    return (d["ts"] - pd.Timestamp(Config().start)).dt.total_seconds() / 86400


def arm_cols(arm, n: int | None = None) -> pd.DataFrame:
    arm = pd.Series([arm] * n) if isinstance(arm, str) else arm
    return pd.DataFrame({f"arm_{a}": (np.asarray(arm) == a).astype(int) for a in ARMS[1:]})


def prod_cols(prod, n: int | None = None) -> pd.DataFrame:
    prod = pd.Series([prod] * n) if isinstance(prod, str) else prod
    return pd.DataFrame({f"prod_{p}": (np.asarray(prod) == p).astype(int) for p in PRODUCTS})


def partner_cols(product: str, partner) -> pd.DataFrame:
    names = [n for n, _, _ in PARTNERS[product]]
    return pd.DataFrame({f"partner_{n}": (np.asarray(partner) == n).astype(int) for n in names})


def _X(d: pd.DataFrame, *extra: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([d[FEATURES].reset_index(drop=True), *[e.reset_index(drop=True) for e in extra]], axis=1)


@dataclass
class Calibrated:
    """LightGBM with an isotonic map fitted on a held-out 20%."""

    model: lgb.LGBMClassifier
    iso: IsotonicRegression

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.iso.predict(self.model.predict_proba(X)[:, 1])

    def predict_np(self, A: np.ndarray) -> np.ndarray:
        """Same as predict on a float array in training column order, without
        sklearn's per-call pandas checks (most of the cost on one-row requests)."""
        return self.iso.predict(self.model.booster_.predict(A))

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values on the raw logit scale, LightGBM native."""
        return self.model.predict(X, pred_contrib=True)


def fit_calibrated(X: pd.DataFrame, y: np.ndarray, seed: int = 0) -> Calibrated:
    cal = np.random.default_rng(seed).random(len(X)) < 0.2
    m = lgb.LGBMClassifier(**LGB_CLF, random_state=seed).fit(X[~cal], y[~cal])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(m.predict_proba(X[cal])[:, 1], y[cal])
    return Calibrated(m, iso)


@dataclass
class Models:
    response: dict[str, Calibrated] = field(default_factory=dict)
    approval: dict[str, Calibrated] = field(default_factory=dict)
    cancel: Calibrated | None = None
    ticket: dict[str, lgb.LGBMRegressor] = field(default_factory=dict)

    def p_apply(self, X: pd.DataFrame, product: str, arm: str) -> np.ndarray:
        return self.response[product].predict(_X(X, arm_cols(arm, len(X))))

    def p_approve(self, X: pd.DataFrame, product: str, partner: str) -> np.ndarray:
        return self.approval[product].predict(_X(X, partner_cols(product, [partner] * len(X))))

    def p_cancel(self, X: pd.DataFrame, product: str, arm: str) -> np.ndarray:
        return self.cancel.predict(_X(X, prod_cols(product, len(X)), arm_cols(arm, len(X))))

    def amount(self, X: pd.DataFrame, product: str) -> np.ndarray:
        return np.exp(self.ticket[product].predict(X[FEATURES]))

    def grid(self, X: pd.DataFrame) -> dict:
        """Every probability decide.score needs, one stacked predict per model.
        Keys: ("apply", p, arm), ("approve", p, partner), ("cancel", p, arm), ("amount", p)."""
        B = X[FEATURES].to_numpy(dtype=float)
        n = len(B)

        def stacked(model, onehots):  # onehots: list of 1-D indicator rows, one per variant
            A = np.vstack([np.hstack([B, np.tile(o, (n, 1))]) for o in onehots])
            return model.predict_np(A).reshape(len(onehots), n)

        arm_oh = [np.array([a == "points", a == "cashback"], float) for a in ARMS]
        out = {}
        for p in PRODUCTS:
            for a, v in zip(ARMS, stacked(self.response[p], arm_oh)):
                out[("apply", p, a)] = v
        for p in CREDIT:
            names = [q for q, _, _ in PARTNERS[p]]
            for q, v in zip(names, stacked(self.approval[p], list(np.eye(len(names))))):
                out[("approve", p, q)] = v
        combos = [(p, a) for p in PRODUCTS for a in ARMS]
        oh = [np.hstack([np.array([p == x for x in PRODUCTS], float), arm_oh[ARMS.index(a)]]) for p, a in combos]
        for (p, a), v in zip(combos, stacked(self.cancel, oh)):
            out[("cancel", p, a)] = v
        for p in ("personal_loan", "fixed_deposit"):
            out[("amount", p)] = np.exp(self.ticket[p].booster_.predict(B))
        return out


def fit_all(train: pd.DataFrame, label_day: float, seed: int = 0) -> tuple[Models, dict]:
    """train: period-A rows joined with features."""
    d_all = observed(train, label_day)
    m = Models()
    diag: dict = {"approval_label_bias": {}}
    for p in PRODUCTS:
        d = d_all[d_all["product"] == p]
        m.response[p] = fit_calibrated(_X(d, arm_cols(d["arm"])), d["applied"].to_numpy().astype(int), seed)
    for p in CREDIT:
        app = d_all[(d_all["product"] == p) & d_all["applied"]]
        mat = app[app["approval_mature"]]
        m.approval[p] = fit_calibrated(_X(mat, partner_cols(p, mat["partner"])), mat["approved"].to_numpy().astype(int), seed)
        diag["approval_label_bias"][p] = {
            "naive_rate_all_rows": float(app["approved_obs"].mean()),
            "rate_mature_rows": float(mat["approved"].mean()),
            "true_rate_all_rows": float(app["approved"].mean()),
            "mature_share": float(app["approval_mature"].mean()),
        }
    conv = d_all[d_all["approved"] & d_all["cancel_mature"]]
    m.cancel = fit_calibrated(_X(conv, prod_cols(conv["product"]), arm_cols(conv["arm"])),
                              conv["cancelled"].to_numpy().astype(int), seed)
    kept = d_all[d_all["approved"] & ~d_all["cancelled"] & d_all["approval_mature"]]
    pl = kept[kept["product"] == "personal_loan"]
    m.ticket["personal_loan"] = lgb.LGBMRegressor(**LGB_REG, random_state=seed).fit(
        pl[FEATURES], np.log(pl["revenue"] / pl["partner"].map(LOAN_RATE)))
    fd = kept[kept["product"] == "fixed_deposit"]
    m.ticket["fixed_deposit"] = lgb.LGBMRegressor(**LGB_REG, random_state=seed).fit(fd[FEATURES], np.log(fd["revenue"] / FD_RATE))
    return m, diag


def psi_reference(ref: np.ndarray, bins: int = 10) -> dict:
    """Bin edges and reference shares for PSI. Edges are de-duplicated, so a
    mostly-zero feature gets fewer, honest bins instead of empty ones."""
    ref = ref[~np.isnan(ref)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([edges[0], edges[0] + 1e-9])
    props = np.histogram(np.clip(ref, edges[0], edges[-1]), edges)[0] / len(ref)
    return {"edges": edges.tolist(), "props": props.tolist()}


def psi(reference: dict, cur: np.ndarray) -> float:
    cur = cur[~np.isnan(cur)]
    if len(cur) == 0:
        return 0.0
    e = np.array(reference["edges"])
    a = np.array(reference["props"]) + 1e-6
    b = np.histogram(np.clip(cur, e[0], e[-1]), e)[0] / len(cur) + 1e-6
    return float(np.sum((b - a) * np.log(b / a)))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def report(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"auc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)),
            "ece": ece(y, p), "base_rate": float(y.mean()), "mean_pred": float(p.mean()), "n": int(len(y))}


def evaluate(m: Models, test: pd.DataFrame, train: pd.DataFrame) -> dict:
    """Quality on a held-out set (final outcomes, no censoring), with a logistic baseline for response."""
    out: dict = {"response": {}, "approval": {}, "cancel": {}}
    for p in PRODUCTS:
        te, tr = test[test["product"] == p], train[train["product"] == p]
        y = te["applied"].to_numpy().astype(int)
        pred = np.zeros(len(te))
        for a in ARMS:
            s = (te["arm"] == a).to_numpy()
            if s.any():
                pred[s] = m.p_apply(te[s], p, a)
        lr = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=3000))
        lr.fit(_X(tr, arm_cols(tr["arm"])), tr["applied"].astype(int))
        out["response"][p] = {"lightgbm": report(y, pred), "logreg": report(y, lr.predict_proba(_X(te, arm_cols(te["arm"])))[:, 1])}
    for p in CREDIT:
        te = test[(test["product"] == p) & test["applied"]]
        pred = m.approval[p].predict(_X(te, partner_cols(p, te["partner"])))
        out["approval"][p] = report(te["approved"].to_numpy().astype(int), pred)
        out["approval"][p]["by_partner"] = {
            q: {"pred": float(pred[(te["partner"] == q).to_numpy()].mean()), "actual": float(te.loc[te["partner"] == q, "approved"].mean())}
            for q, _, _ in PARTNERS[p]}
    conv = test[test["approved"]]
    pc = m.cancel.predict(_X(conv, prod_cols(conv["product"]), arm_cols(conv["arm"])))
    out["cancel"] = report(conv["cancelled"].to_numpy().astype(int), pc)
    return out
