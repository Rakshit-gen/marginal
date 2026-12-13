import numpy as np
import pandas as pd

from marginal import sim


def test_simulation_is_consistent(tmp_path):
    stats = sim.simulate(sim.Config(n_users=3000, seed=1), tmp_path)
    imps = pd.read_parquet(tmp_path / "raw" / "impressions.parquet")
    truth = dict(np.load(tmp_path / "truth" / "impressions.npz"))
    rounds = len(sim.Config().history) + 2
    assert len(imps) == rounds * 3000 == truth["margin"].shape[0]
    assert (imps["impression_id"] == np.arange(len(imps))).all()
    # outcomes follow the funnel
    assert not (imps["approved"] & ~imps["applied"]).any()
    assert not (imps["cancelled"] & ~imps["approved"]).any()
    # logged propensities are valid and match the truth arrays' eligibility
    assert ((imps["propensity"] > 0) & (imps["propensity"] <= 1)).all()
    k = imps["action"].to_numpy()
    assert np.isfinite(truth["margin"][np.arange(len(k)), k]).all()
    # realised margin agrees with expected margin on average
    exp = truth["margin"][np.arange(len(k)), k].mean()
    assert abs(imps["margin"].mean() - exp) < 0.15 * abs(exp) + 30
    # all four response types and some abusers exist
    assert min(stats["type_mix"].values()) > 0.03
    assert stats["abusers"] > 0
    # some period-A conversions are still pending on the label day
    assert 0 < stats["period_a_conversions_unseen_on_label_day"] < 1


def test_negative_responders_lose_conversion():
    rng = np.random.default_rng(0)
    u = sim.latent(sim.Config(n_users=5000), rng)
    types = sim.response_types(u, sim.need(u, False), rng)
    lg = sim.apply_logits(u, sim.need(u, False), types)
    for j in range(len(sim.PRODUCTS)):
        neg = types[:, j] == sim.TYPES.index("negative")
        per = types[:, j] == sim.TYPES.index("persuadable")
        assert (lg[neg, j, 2] < lg[neg, j, 0]).all()
        assert (lg[per, j, 2] > lg[per, j, 0]).all()
