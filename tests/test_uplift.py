import numpy as np
import pandas as pd

from marginal import uplift
from marginal.models import FEATURES


def test_dr_learner_recovers_heterogeneous_effect_under_confounding():
    rng = np.random.default_rng(0)
    n = 12000
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    x0, x1 = X[FEATURES[0]].to_numpy(), X[FEATURES[1]].to_numpy()
    tau = np.where(x0 > 0, 0.15, -0.05)  # persuadables and negative responders
    # the logging policy gives cashback to high-x1 users, who also apply more
    p_cash = 1 / (1 + np.exp(-1.5 * x1))
    p = np.stack([1 - p_cash, np.zeros(n), p_cash], axis=1) * 0.9 + 0.1 / 3
    arm = np.array(["none", "points", "cashback"])[(p.cumsum(1) < rng.random(n)[:, None]).sum(1)]
    base = 1 / (1 + np.exp(-(-1.5 + 0.8 * x1)))
    applied = rng.random(n) < np.clip(base + (arm == "cashback") * tau, 0, 1)
    d = X.assign(arm=arm, applied=applied, p_arm_none=p[:, 0], p_arm_points=p[:, 1], p_arm_cashback=p[:, 2],
                 random_slice=False)
    naive = applied[arm == "cashback"].mean() - applied[arm == "none"].mean()
    est = uplift.fit_one(d, "dr").effect(X, "cashback")
    assert abs(est.mean() - tau.mean()) < abs(naive - tau.mean())
    assert abs(est.mean() - tau.mean()) < 0.02
    assert uplift.auuc_normalised(est, tau) > 0.6
