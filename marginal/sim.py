"""Synthetic finance marketplace with planted ground truth.

Every user has hidden traits (engagement, creditworthiness, deal sensitivity,
cash stress) and, per product, a hidden response type:

  sure thing      applies with or without an incentive
  persuadable     applies mainly because of an incentive
  lost cause      does not apply either way
  negative        an incentive makes them less likely to apply

A small share of accounts are reward abusers: new installs, several accounts
on one device, take every cashback and cancel inside the cooling-off window,
so the platform pays the incentive and loses the commission.

Time runs over 150 days. Offers are logged in four rounds:
  H1, H2 (days 50-90) earlier offers from the same rules; they are never trained
                    on, but they give each user a response history
  A (days 90-120)   training period
  B (days 120-150)  temporal holdout, with drift: a gold price shock cuts gold
                    demand, festive spending raises loan need, and lender_a
                    tightens its approval cut-off.
Training labels are read on day 130. Applications are seen at once;
disbursals and card activations arrive days later, so the newest period-A
rows have censored conversion labels.

Models only ever see the raw events. The truth arrays are kept apart and used
to grade them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = ["personal_loan", "credit_card", "fixed_deposit", "insurance", "mf_sip", "digital_gold"]
CREDIT = {"personal_loan", "credit_card"}
ARMS = ["none", "points", "cashback"]
TYPES = ["sure", "persuadable", "lost", "negative"]
# Partners: (name, approval intercept in period A, commission). Loan commission
# is a share of the ticket, card commission a flat fee per activated card.
PARTNERS = {
    "personal_loan": [("lender_a", -0.6, 0.030), ("lender_b", 0.2, 0.024), ("lender_c", 1.0, 0.015)],
    "credit_card": [("issuer_a", -0.4, 2500.0), ("issuer_b", 0.3, 1800.0), ("issuer_c", 1.1, 1100.0)],
}
DRIFT_APPROVAL = {"lender_a": -0.7}  # lender_a tightens in period B
REPEATABLE = {"mf_sip", "digital_gold"}
REJECTION_PENALTY = 400.0  # assumed lifetime-value loss when a user is declined
FATIGUE_MULT = 0.75  # apply-probability multiplier when offered within 14 days
POINTS_SHARE = 0.25  # points face value as a share of the cashback amount
POINTS_REDEEM = 0.6  # share of points a normal user ever redeems (breakage 40%)
MAX_DELAY = {"personal_loan": 21, "credit_card": 30, "fixed_deposit": 5, "insurance": 5, "mf_sip": 2, "digital_gold": 2}
COMMISSION_FLAT = {"insurance": 3000.0, "mf_sip": 450.0, "digital_gold": 45.0}
CASHBACK_FLAT = {"credit_card": 1000.0, "insurance": 600.0, "mf_sip": 150.0, "digital_gold": 25.0}


def actions() -> list[tuple[str, str, str]]:
    out = []
    for p in PRODUCTS:
        partners = [n for n, _, _ in PARTNERS[p]] if p in PARTNERS else ["platform"]
        for partner in partners:
            for arm in ARMS:
                out.append((p, partner, arm))
    return out


ACTIONS = actions()
NONE_OF = np.array([ACTIONS.index((p, q, "none")) for p, q, _ in ACTIONS])  # same offer, no incentive


@dataclass(frozen=True)
class Config:
    n_users: int = 100_000
    history_days: int = 150
    history: tuple[tuple[int, int], ...] = ((50, 70), (70, 90))  # earlier offer rounds, logged the same way
    period_a: tuple[int, int] = (90, 120)
    period_b: tuple[int, int] = (120, 150)
    label_day: int = 130  # day the training labels are read
    random_slice: float = 0.10  # share of impressions served uniformly at random
    abuse_share: float = 0.03
    seed: int = 7
    start: datetime = datetime(2026, 4, 1)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def latent(cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_users
    tier = rng.choice([1, 2, 3], size=n, p=[0.3, 0.4, 0.3])
    income = np.exp(rng.normal(np.log(np.select([tier == 1, tier == 2], [62_000, 40_000], 26_000)), 0.55))
    log_inc = (np.log(income) - np.log(40_000)) / 0.6
    engagement = rng.normal(size=n)
    credit = 0.45 * log_inc + np.sqrt(1 - 0.45**2) * rng.normal(size=n)
    stress = -0.35 * log_inc + np.sqrt(1 - 0.35**2) * rng.normal(size=n)
    deal = np.clip(rng.beta(2, 5, size=n) + 0.12 * (tier == 3) - 0.08 * (log_inc > 1), 0.01, 0.99)
    abuser = rng.random(n) < cfg.abuse_share
    install_age = np.where(abuser, rng.integers(1, 30, n), rng.integers(20, 900, n))
    device_accounts = np.where(abuser, rng.integers(2, 6, n), 1 + (rng.random(n) < 0.04))
    age = rng.integers(21, 61, size=n)
    df = pd.DataFrame({
        "user_id": np.arange(n), "city_tier": tier, "income": income, "log_inc": log_inc,
        "engagement": engagement, "credit": credit, "stress": stress, "deal": deal, "age": age,
        "salaried": rng.random(n) < _sig(0.3 + 0.6 * log_inc),
        "thin_file": rng.random(n) < _sig(-0.9 - 0.5 * (tier == 1) + 0.6 * (age < 27)),
        "abuser": abuser, "install_age_days": install_age, "device_accounts": device_accounts,
    })
    holds = {
        "personal_loan": _sig(-2.0 + 0.8 * stress),
        "credit_card": _sig(-1.2 + 0.9 * log_inc + 0.5 * credit - 1.5 * df["thin_file"]),
        "fixed_deposit": _sig(-2.2 + 0.5 * log_inc - 0.6 * stress + 0.03 * (age - 40)),
        "insurance": _sig(-1.8 + 0.04 * (age - 35) + 0.3 * log_inc),
        "mf_sip": _sig(-2.0 + 0.6 * log_inc + 0.3 * engagement),
        "digital_gold": _sig(-1.6 + 2.0 * deal),
    }
    for p, pr in holds.items():
        df[f"holds_{p}"] = (rng.random(n) < pr) & ~abuser  # abusers are fresh accounts
    return df


def need(u: pd.DataFrame, drift: bool) -> np.ndarray:
    """How much each user needs each product, shape (users, products)."""
    e, li, s, c, d = (u[k].to_numpy() for k in ["engagement", "log_inc", "stress", "credit", "deal"])
    age_z = (u["age"].to_numpy() - 40) / 11
    cols = [
        0.45 * e + 0.9 * s - 0.2 * li + (0.35 if drift else 0.0),  # festive season lifts loan need
        0.4 * e + 0.5 * li + 0.3 * c,
        0.3 * e + 0.6 * li - 0.7 * s + 0.3 * age_z,
        0.3 * e + 0.5 * age_z + 0.2 * li,
        0.5 * e + 0.5 * li - 0.3 * s,
        0.4 * e + 2.2 * (d - 0.3) - (0.9 if drift else 0.0),  # gold price shock
    ]
    return np.stack(cols, axis=1)


def response_types(u: pd.DataFrame, nd: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hidden type per (user, product), fixed across periods."""
    d = u["deal"].to_numpy()[:, None]
    c = u["credit"].to_numpy()[:, None]
    p_sure = 0.30 * _sig(1.5 * nd - 1.0)
    p_neg = 0.05 + 0.10 * (c > 1.0)  # well-off users who read incentives as pushy
    p_pers = (1 - p_sure - p_neg) * np.clip(0.15 + 1.1 * d, 0, 0.85)
    r = rng.random(nd.shape)
    t = np.full(nd.shape, 2)
    t[r < p_sure + p_pers + p_neg] = 3
    t[r < p_sure + p_pers] = 1
    t[r < p_sure] = 0
    return t


GAIN = {  # incentive strength on the logit scale, (points, cashback)
    "personal_loan": (0.3, 1.1), "credit_card": (0.35, 1.2), "fixed_deposit": (0.25, 0.8),
    "insurance": (0.3, 1.0), "mf_sip": (0.35, 0.9), "digital_gold": (0.6, 1.3),
}


def apply_logits(u: pd.DataFrame, nd: np.ndarray, types: np.ndarray) -> np.ndarray:
    """Logit of applying per (user, product, arm)."""
    d = u["deal"].to_numpy()[:, None]
    base = np.select(
        [types == 0, types == 1, types == 2, types == 3],
        [0.6 + 0.4 * nd, -2.6 + 0.4 * nd, -5.5 + 0.2 * nd, -1.6 + 0.4 * nd],
    )
    out = np.repeat(base[:, :, None], 3, axis=2)
    for j, p in enumerate(PRODUCTS):
        for a in (1, 2):
            g = GAIN[p][a - 1]
            shift = np.select(
                [types[:, j] == 0, types[:, j] == 1, types[:, j] == 2, types[:, j] == 3],
                [0.08 * g, g * (1.0 + 2.2 * d[:, 0]), 0.0, -0.9 * g],
            )
            out[:, j, a] += shift
    return out


def approval_prob(u: pd.DataFrame, product: str, drift: bool) -> np.ndarray:
    """P(approved) per partner, shape (users, partners). Partners use the
    bureau and income, so thin-file users get declined more."""
    c, li, s, thin = (u[k].to_numpy() for k in ["credit", "log_inc", "stress", "thin_file"])
    ab = u["abuser"].to_numpy()
    cols = []
    for name, a, _ in PARTNERS[product]:
        a = a + (DRIFT_APPROVAL.get(name, 0.0) if drift else 0.0)
        cols.append(_sig(a + 1.7 * c + 0.4 * li - 0.5 * s - 0.8 * thin - 1.5 * ab))
    return np.stack(cols, axis=1)


def cancel_prob(u: pd.DataFrame) -> np.ndarray:
    """P(cancelled in the cooling-off window | converted), shape (users, products, arms).
    Abusers cancel almost every incentivised conversion; normal users cancel a
    little more when the conversion was bought with cashback."""
    n = len(u)
    ab = u["abuser"].to_numpy()[:, None]
    out = np.zeros((n, len(PRODUCTS), 3))
    out[:, :, 0] = 0.03
    out[:, :, 1] = 0.04
    out[:, :, 2] = 0.09
    out[:, :, 1:] = np.where(ab[:, :, None], 0.92, out[:, :, 1:])
    return out


def economics(u: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Commission and incentive face value per (user, action)."""
    n = len(u)
    inc = u["income"].to_numpy()
    ticket = np.clip(inc * rng.uniform(3, 9, size=n), 50_000, 1_500_000)
    fd_amt = np.clip(inc * rng.uniform(0.5, 4, size=n), 10_000, 2_000_000)
    rev = np.zeros((n, len(ACTIONS)))
    face = np.zeros_like(rev)
    for k, (p, partner, arm) in enumerate(ACTIONS):
        if p == "personal_loan":
            rev[:, k] = ticket * dict((nm, cm) for nm, _, cm in PARTNERS[p])[partner]
            cb = np.minimum(5000.0, 0.008 * ticket)
        elif p == "credit_card":
            rev[:, k] = dict((nm, cm) for nm, _, cm in PARTNERS[p])[partner]
            cb = np.full(n, CASHBACK_FLAT[p])
        elif p == "fixed_deposit":
            rev[:, k] = 0.005 * fd_amt
            cb = np.minimum(500.0, 0.001 * fd_amt)
        else:
            rev[:, k] = COMMISSION_FLAT[p]
            cb = np.full(n, CASHBACK_FLAT[p])
        face[:, k] = {"none": 0.0, "points": POINTS_SHARE, "cashback": 1.0}[arm] * cb
    return rev, face


@dataclass
class Period:
    """Everything true about one period, per user and action."""

    p_apply: np.ndarray  # (users, actions), before fatigue
    p_approve: np.ndarray  # (users, actions), 1 for non-credit
    p_cancel: np.ndarray  # (users, actions)
    redeem: np.ndarray  # (users, actions) share of incentive face value actually paid


def period_truth(u, types, rev, drift: bool) -> Period:
    nd = need(u, drift)
    logit = apply_logits(u, nd, types)
    canc = cancel_prob(u)
    appr = {p: approval_prob(u, p, drift) for p in CREDIT}
    ab = u["abuser"].to_numpy()
    n = len(u)
    p_app = np.zeros((n, len(ACTIONS)))
    p_ok = np.ones_like(p_app)
    p_c = np.zeros_like(p_app)
    red = np.zeros_like(p_app)
    for k, (p, partner, arm) in enumerate(ACTIONS):
        j, a = PRODUCTS.index(p), ARMS.index(arm)
        pa = _sig(logit[:, j, a])
        if a > 0 and p != "personal_loan":
            pa = np.where(ab, 0.85, pa)  # abusers take every incentive they can flip
        p_app[:, k] = pa
        if p in CREDIT:
            p_ok[:, k] = appr[p][:, [n_ for n_, _, _ in PARTNERS[p]].index(partner)]
        p_c[:, k] = canc[:, j, a]
        red[:, k] = {"none": 0.0, "points": 1.0, "cashback": 1.0}[arm]
        if arm == "points":
            red[:, k] = np.where(ab, 1.0, POINTS_REDEEM)
    return Period(p_app, p_ok, p_c, red)


def expected_margin(per: Period, rev, face, fatigued) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True expected profit, P(apply) and P(convert) per (row, action).

    profit = P(apply) * P(approve) * [(1 - P(cancel)) * commission - redeemed incentive]
             - P(apply) * (1 - P(approve)) * rejection_penalty
    The incentive is paid at conversion, so a cancelled conversion still costs it.
    """
    mult = np.where(fatigued, FATIGUE_MULT, 1.0)[:, None]
    pa = per.p_apply * mult
    conv = pa * per.p_approve
    profit = conv * ((1 - per.p_cancel) * rev - per.redeem * face) - pa * (1 - per.p_approve) * REJECTION_PENALTY
    return profit, pa, conv


def eligible_mask(u: pd.DataFrame) -> np.ndarray:
    m = np.ones((len(u), len(ACTIONS)), dtype=bool)
    for k, (p, _, _) in enumerate(ACTIONS):
        if p not in REPEATABLE:
            m[:, k] = ~u[f"holds_{p}"].to_numpy()
    return m


def logging_probs(u: pd.DataFrame, elig: np.ndarray, rng: np.random.Generator, eps: float = 0.0,
                  temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Action probabilities of the old rule-based system, mixed with uniform at rate eps.

    Product rules use coarse segments (tier, salaried). Cashback goes mostly to
    the most active users ("reward your best customers"), which confounds the
    incentive with engagement. Loans and cards go to the top-commission partner
    60% of the time. temperature < 1 makes the rules more deterministic, used
    by the overlap study.
    """
    n = len(u)
    tier = u["city_tier"].to_numpy()
    sal = u["salaried"].to_numpy()
    sess = u["engagement"].to_numpy() + 0.5 * rng.normal(size=n)
    prod_score = np.stack([0.4 * (tier == 3) + 0.2, 0.6 * sal + 0.3 * (tier == 1), 0.5 * (tier == 1),
                           0.3 * np.ones(n), 0.4 * sal, 0.5 * (tier >= 2)], axis=1)
    hi = sess > 0.5
    arm_p = np.stack([np.where(hi, 0.25, 0.55), np.full(n, 0.25), np.where(hi, 0.5, 0.2)], axis=1)
    probs = np.zeros((n, len(ACTIONS)))
    for k, (p, partner, arm) in enumerate(ACTIONS):
        pp = np.exp(prod_score[:, PRODUCTS.index(p)])
        if p in PARTNERS:
            first = partner == PARTNERS[p][0][0]
            part_p = 0.6 + 0.4 / 3 if first else 0.4 / 3
        else:
            part_p = 1.0
        probs[:, k] = (pp * part_p * arm_p[:, ARMS.index(arm)]) ** (1.0 / temperature)
    probs *= elig
    probs /= probs.sum(axis=1, keepdims=True)
    uniform = elig / elig.sum(axis=1, keepdims=True)
    return (1 - eps) * probs + eps * uniform, arm_p


def sample_actions(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cum = probs.cumsum(axis=1)
    return np.minimum((rng.random(len(probs))[:, None] > cum).sum(axis=1), probs.shape[1] - 1)


def _events(cfg: Config, u: pd.DataFrame, rng: np.random.Generator):
    n, days = len(u), cfg.history_days
    e, li, s, d = (u[k].to_numpy() for k in ["engagement", "log_inc", "stress", "deal"])
    inc = u["income"].to_numpy()
    ab = u["abuser"].to_numpy()

    rate = np.exp(-1.7 + 0.5 * e + 0.15 * li) * np.where(ab, 0.3, 1.0)
    cnt = rng.poisson(rate * days)
    uid = np.repeat(np.arange(n), cnt)
    m = len(uid)
    day = rng.uniform(0, days, size=m)
    drift = day >= cfg.period_b[0]
    ts = cfg.start + pd.to_timedelta(day, unit="D")
    gold_w = (0.05 + 0.25 * d[uid]) * np.where(drift, 0.4, 1.0)
    cat_p = np.stack([np.full(m, 0.35), np.full(m, 0.35), np.full(m, 0.15), gold_w,
                      0.15 * u["holds_personal_loan"].to_numpy()[uid]], axis=1)
    cat_p /= cat_p.sum(axis=1, keepdims=True)
    cat = np.array(["p2p", "merchant", "bills", "gold", "emi"])[(rng.random(m)[:, None] > cat_p.cumsum(axis=1)).sum(axis=1).clip(0, 4)]
    amount = np.round(np.exp(rng.normal(np.log(inc[uid] * 0.03), 0.9)) * np.where(drift, 1.3, 1.0), 2)
    failed = rng.random(m) < _sig(-3.2 + 1.1 * s[uid])
    tx = pd.DataFrame({"user_id": uid, "ts": ts, "category": cat, "amount": amount, "failed": failed})
    sal_u = np.flatnonzero(u["salaried"].to_numpy())
    months = days // 30
    sal = pd.DataFrame({
        "user_id": np.repeat(sal_u, months),
        "ts": np.tile([cfg.start + timedelta(days=30 * k + 1) for k in range(months)], len(sal_u)),
        "category": "salary",
        "amount": np.round(np.repeat(inc[sal_u], months) * rng.uniform(0.95, 1.05, len(sal_u) * months), 2),
        "failed": False,
    })
    tx = pd.concat([tx, sal], ignore_index=True)

    srate = np.exp(-1.4 + 0.8 * e) * np.where(ab, 2.0, 1.0)
    scnt = rng.poisson(srate * days)
    suid = np.repeat(np.arange(n), scnt)
    sm = len(suid)
    redeem = rng.random(sm) < np.where(ab[suid], 0.5, 0.03 + 0.25 * d[suid])
    dur = rng.gamma(2, 60, sm)
    dur[rng.random(sm) < 0.05] = np.nan  # client did not report duration
    sess = pd.DataFrame({"user_id": suid, "ts": cfg.start + pd.to_timedelta(rng.uniform(0, days, size=sm), unit="D"),
                         "event": np.where(redeem, "points_redeem", "open"), "duration_s": dur})

    consent = rng.random(n) < _sig(0.2 + 0.4 * e)
    cu = np.flatnonzero(consent)
    balances = pd.concat([
        pd.DataFrame({"user_id": cu, "month_end": cfg.start + timedelta(days=30 * (k + 1) - 1),
                      "avg_balance": np.round(inc[cu] * np.exp(rng.normal(0.3 - 0.6 * s[cu] + 0.3 * li[cu], 0.5)), 2)})
        for k in range(months)
    ], ignore_index=True)
    score = np.where(u["thin_file"], np.nan, np.clip(680 + 75 * u["credit"] + rng.normal(0, 30, n), 300, 900)).round()
    bureau = pd.DataFrame({"user_id": np.arange(n), "pulled_at": cfg.start, "score": score})
    return tx, sess, balances, bureau


def _programs(u: pd.DataFrame, rng: np.random.Generator):
    """Loyalty points (observational) and a membership price experiment.

    Points: engaged users earn points as a side effect of using the app, so a
    raw comparison of points users with everyone mixes engagement with the
    effect of points.

    Membership: a waitlist (engaged users join it more). Each waitlisted user
    is randomly assigned one arm of PRICE_ARMS: no offer (control), free, or a
    monthly fee. They join if their willingness to pay covers the fee (85%
    take the free offer).
    Members get extra purchases (commission lift) and a value-back share of
    commission. Willingness to pay is only loosely related to how much
    membership changes behaviour, which is the point of testing prices.
    """
    n = len(u)
    e, d, li = (u[k].to_numpy() for k in ["engagement", "deal", "log_inc"])
    held = sum(u[f"holds_{p}"].to_numpy().astype(float) for p in PRODUCTS)
    points = rng.random(n) < _sig(-0.8 + 1.4 * e + 1.5 * (d - 0.3))
    ppc0 = held + rng.poisson(np.exp(-1.4 + 0.55 * e + 0.2 * li))
    ppc1 = ppc0 + rng.poisson(0.05 + 0.22 * d)

    waitlist = rng.random(n) < _sig(-1.3 + 0.9 * e)
    arm = rng.choice(len(PRICE_ARMS), size=n)  # index into PRICE_ARMS; 0 is the no-offer control
    comm0 = np.exp(rng.normal(np.log(900) + 0.5 * e + 0.4 * li, 0.6))
    comm1 = comm0 * (1.03 + 0.9 * d**1.5)
    vb = VALUEBACK * comm1
    wtp = np.exp(rng.normal(np.log(40) + 0.6 * li + 0.3 * e, 0.8))  # rupees per month
    joins = {"control": np.zeros(n, dtype=bool), "free": rng.random(n) < 0.85}
    for f in FEES[1:]:
        joins[str(f)] = wtp >= f
    joined = waitlist & np.choose(arm, [joins[a] for a in PRICE_ARMS])
    fee = np.array([0.0] + [float(f) for f in FEES])[arm]
    obs = pd.DataFrame({
        "user_id": np.arange(n), "points_engaged": points, "products_90d": np.where(points, ppc1, ppc0),
        "waitlist": waitlist, "price_arm": np.where(waitlist, np.array(PRICE_ARMS)[arm], ""), "joined": joined,
        "commission_90d": np.where(joined, comm1, comm0).round(2),
        "valueback_90d": np.where(joined, vb, 0.0).round(2),
        "fees_90d": np.where(joined, 3 * fee, 0.0),
    })
    truth = pd.DataFrame({"user_id": np.arange(n), "ppc0": ppc0, "ppc1": ppc1, "comm0": comm0, "comm1": comm1,
                          "valueback1": vb, "wtp": wtp, **{f"joins_{a}": joins[a] for a in PRICE_ARMS}})
    return obs, truth


FEES = [0, 49, 99, 149]  # monthly fee in rupees; 0 is the free offer
PRICE_ARMS = ["control", "free", "49", "99", "149"]
VALUEBACK = 0.18


def simulate(cfg: Config, out: Path) -> dict:
    rng = np.random.default_rng(cfg.seed)
    u = latent(cfg, rng)
    types = response_types(u, need(u, False), rng)
    rev, face = economics(u, rng)
    per = {"A": period_truth(u, types, rev, False), "B": period_truth(u, types, rev, True)}
    elig = eligible_mask(u)
    tx, sess, balances, bureau = _events(cfg, u, rng)

    n = cfg.n_users
    rows, truth = [], []
    last = np.full(n, -1e9)
    per.update({f"H{i + 1}": per["A"] for i in range(len(cfg.history))})
    rounds = [(f"H{i + 1}", w) for i, w in enumerate(cfg.history)] + [("A", cfg.period_a), ("B", cfg.period_b)]
    for name, (lo, hi) in rounds:
        day = rng.uniform(lo, hi, size=n)
        fatigued = day - last < 14
        is_rand = rng.random(n) < cfg.random_slice
        probs, arm_p = logging_probs(u, elig, rng)
        probs = np.where(is_rand[:, None], elig / elig.sum(axis=1, keepdims=True), probs)
        arm_p = np.where(is_rand[:, None], 1.0 / 3, arm_p)
        pick = sample_actions(probs, rng)
        P = per[name]
        profit, pa, conv = expected_margin(P, rev, face, fatigued)
        profit[~elig] = np.nan
        i = np.arange(n)
        applied = rng.random(n) < pa[i, pick]
        approved = applied & (rng.random(n) < P.p_approve[i, pick])
        cancelled = approved & (rng.random(n) < P.p_cancel[i, pick])
        delay = np.ceil(rng.uniform(0, 1, n) * np.array([MAX_DELAY[ACTIONS[k][0]] for k in pick]))
        conv_day = day + delay
        paid = np.where(approved, P.redeem[i, pick] * face[i, pick], 0.0)
        revenue = np.where(approved & ~cancelled, rev[i, pick], 0.0)
        margin = revenue - paid - REJECTION_PENALTY * (applied & ~approved)
        # what the platform can see on label_day: applications at once, the rest after the delay
        seen = conv_day <= cfg.label_day
        rows.append(pd.DataFrame({
            "user_id": i, "period": name, "ts": cfg.start + pd.to_timedelta(day, unit="D"),
            "product": [ACTIONS[k][0] for k in pick], "partner": [ACTIONS[k][1] for k in pick],
            "arm": [ACTIONS[k][2] for k in pick], "action": pick, "propensity": probs[i, pick],
            "p_arm_none": arm_p[:, 0], "p_arm_points": arm_p[:, 1], "p_arm_cashback": arm_p[:, 2],
            "random_slice": is_rand, "applied": applied, "approved": approved, "cancelled": cancelled,
            "conversion_day": conv_day, "decision_ts": cfg.start + pd.to_timedelta(conv_day, unit="D"),
            "seen_by_label_day": seen,
            "revenue": revenue.round(2), "incentive_paid": paid.round(2), "margin": margin.round(2),
        }))
        truth.append({"margin": profit, "p_apply": pa, "p_conv": conv, "p_keep": 1 - P.p_cancel,
                      "rev": rev, "face": face, "redeem": P.redeem, "p_approve": P.p_approve})
        last = day

    imps = pd.concat(rows, ignore_index=True)
    order = np.argsort(imps["ts"].to_numpy(), kind="stable")
    imps = imps.iloc[order].reset_index(drop=True)
    imps.insert(0, "impression_id", np.arange(len(imps)))
    truth_arr = {k: np.concatenate([t[k] for t in truth])[order].astype(np.float32) for k in truth[0]}
    programs, programs_truth = _programs(u, rng)

    users = u[["user_id", "city_tier", "age", "salaried", "install_age_days", "device_accounts"]
              + [f"holds_{p}" for p in PRODUCTS]].copy()
    di = (u["income"] * np.exp(rng.normal(0.1, 0.35, n))).round(-2)
    users["declared_income"] = np.where(rng.random(n) < 0.15, np.nan, di)  # skipped on signup

    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(parents=True, exist_ok=True)
    for name, df in [("users", users), ("transactions", tx), ("sessions", sess), ("balances", balances),
                     ("bureau", bureau), ("impressions", imps), ("programs", programs)]:
        df.to_parquet(out / "raw" / f"{name}.parquet", index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
    np.savez_compressed(out / "truth" / "impressions.npz", **truth_arr)
    programs_truth.to_parquet(out / "truth" / "programs.parquet", index=False)
    lat = u.copy()
    for j, p in enumerate(PRODUCTS):
        lat[f"type_{p}"] = np.array(TYPES)[types[:, j]]
    lat.to_parquet(out / "truth" / "latent.parquet", index=False)
    a = imps[imps["period"] == "A"]
    return {
        "users": n, "transactions": len(tx), "sessions": len(sess), "impressions": len(imps),
        "apply_rate": float(imps["applied"].mean()),
        "approval_rate_credit": float(imps.loc[imps["product"].isin(CREDIT) & imps["applied"], "approved"].mean()),
        "cancel_rate": float(imps.loc[imps["approved"], "cancelled"].mean()),
        "period_a_conversions_unseen_on_label_day": float(1 - a.loc[a["approved"], "seen_by_label_day"].mean()),
        "type_mix": {t: float((types == i).mean()) for i, t in enumerate(TYPES)},
        "abusers": int(u["abuser"].sum()),
    }
