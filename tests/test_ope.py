import numpy as np

from marginal import ope


def test_ips_and_dr_unbiased_with_known_propensities():
    rng = np.random.default_rng(0)
    n, k = 4000, 4
    mean = rng.normal(0, 1, (n, k))
    target = np.argmax(mean, axis=1)
    true = mean[np.arange(n), target].mean()
    probs = rng.dirichlet(np.ones(k) * 2, size=n)
    est = {"ips": [], "dr": [], "snips": []}
    for r in range(200):
        logged = np.array([rng.choice(k, p=p) for p in probs]) if r == 0 else (probs.cumsum(1) < rng.random(n)[:, None]).sum(1)
        reward = mean[np.arange(n), logged] + rng.normal(0, 1, n)
        q_hat = mean + rng.normal(0, 0.5, (n, k))  # a noisy reward model
        v = ope.point(target, logged, probs[np.arange(n), logged], reward, q_hat)
        for key in est:
            est[key].append(v[key])
    for key in est:
        assert abs(np.mean(est[key]) - true) < 0.03, key
    assert np.std(est["dr"]) < np.std(est["ips"])
