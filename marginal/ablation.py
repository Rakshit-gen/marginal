"""How much the response-history features and the older offer rounds are worth,
against the ceiling of knowing every user's true response type. Same data,
same budget, S-learner allocation, true expected profit per user.

    python -m marginal.ablation    # after `python -m marginal.run all`
Writes reports/history_ablation.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from marginal import decide
from marginal import models as M
from marginal.run import ROOT, load_frame, policy_truth, split
from marginal.sim import PRODUCTS, TYPES

data = ROOT / "data"
df = load_frame(data)
truth = dict(np.load(data / "truth" / "impressions.npz"))
budget_pu = json.loads((ROOT / "reports" / "results.json").read_text())["config"]["budget_per_user"]
lat = pd.read_parquet(data / "truth" / "latent.parquet")
types = [f"is_{t}_{p}" for p in PRODUCTS for t in TYPES]
for p in PRODUCTS:
    for t in TYPES:
        lat[f"is_{t}_{p}"] = (lat[f"type_{p}"] == t).astype(float)
base = [f for f in M.FEATURES if not f.startswith("hist_")]
everything = list(M.FEATURES)


def run(features: list[str], period_a_only: bool, with_types: bool = False) -> list[float]:
    d = df.merge(lat[["user_id", *types]], on="user_id").sort_values("impression_id").reset_index(drop=True) if with_types else df
    train, hold_a, hold_b = split(d)
    if period_a_only:
        train = train[train["period"] == "A"]
    M.FEATURES[:] = features
    try:
        models, _ = M.fit_all(train, 130)
        out = []
        for h in (hold_a, hold_b):
            sc = decide.score(h, models, None, "s", 0.35, 14.0)
            ch = decide.allocate(sc.profit, sc.spend, budget_pu * len(h)).choice
            out.append(policy_truth(ch, truth, h["impression_id"].to_numpy())["net_profit_per_user"])
        return out
    finally:
        M.FEATURES[:] = everything


res = {
    "no_history_period_A_rows": run(base, True),
    "history_features_period_A_rows": run(everything, True),
    "history_features_all_rounds": run(everything, False),
    "true_types_period_A_rows": run(base + types, True, with_types=True),
}
res = {k: dict(zip(["period_A_holdout", "period_B_temporal"], v)) for k, v in res.items()}
Path(ROOT / "reports" / "history_ablation.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
