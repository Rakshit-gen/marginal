"""Off-policy evaluation: what would a new policy have earned on traffic the
old policy served? Estimators ported from ~/dev/hindsight.

  IPS        importance-weighted mean of logged rewards where actions match
  clip-IPS   IPS with weights capped, trading bias for variance
  SNIPS      IPS normalised by the sum of weights
  DM         the reward model's own prediction for the new policy
  DR         DM plus an IPS correction of the model's error

Target policies here are deterministic: weight = 1/p_logged where the new
policy agrees with the logged action, else 0. With 30 actions and an old
policy that rarely does what the new one would, matches are few and weights
large; overlap_study measures how each estimator behaves as overlap shrinks.
"""

from __future__ import annotations

import numpy as np

from marginal import sim
from marginal.sim import REJECTION_PENALTY

CLIP = 50.0


def _terms(chosen, logged, prop, reward, q_hat):
    n = len(chosen)
    w = (chosen == logged) / prop
    q_pi = q_hat[np.arange(n), chosen]
    q_log = q_hat[np.arange(n), logged]
    return w, q_pi, q_log


def point(chosen, logged, prop, reward, q_hat) -> dict:
    w, q_pi, q_log = _terms(chosen, logged, prop, reward, q_hat)
    wc = np.minimum(w, CLIP)
    return {
        "ips": float(np.mean(w * reward)),
        "clip_ips": float(np.mean(wc * reward)),
        "snips": float(np.sum(w * reward) / max(w.sum(), 1e-12)),
        "dm": float(q_pi.mean()),
        "dr": float(np.mean(q_pi + w * (reward - q_log))),
    }


def estimates(chosen, logged, prop, reward, q_hat, boot: int = 200, seed: int = 0) -> dict:
    full = point(chosen, logged, prop, reward, q_hat)
    rng = np.random.default_rng(seed)
    n = len(chosen)
    draws = {k: [] for k in full}
    for _ in range(boot):
        b = rng.integers(0, n, n)
        for k, v in point(chosen[b], logged[b], prop[b], reward[b], q_hat[b]).items():
            draws[k].append(v)
    w = (chosen == logged) / prop
    out = {k: {"value": v, "ci95": [float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5))]} for k, v in full.items()}
    out["match_rate"] = float((chosen == logged).mean())
    out["effective_n"] = float(w.sum() ** 2 / max((w**2).sum(), 1e-12))
    out["max_weight"] = float(w.max())
    return out


def sample_rewards(truth: dict, rows: np.ndarray, acts: np.ndarray, rng) -> np.ndarray:
    """Draw one realised profit per row from the true outcome distributions."""
    i = rows
    applied = rng.random(len(i)) < truth["p_apply"][i, acts]
    approved = applied & (rng.random(len(i)) < truth["p_approve"][i, acts])
    kept = approved & (rng.random(len(i)) < truth["p_keep"][i, acts])
    paid = approved * truth["redeem"][i, acts] * truth["face"][i, acts]
    return kept * truth["rev"][i, acts] - paid - REJECTION_PENALTY * (applied & ~approved)


def overlap_study(latent, elig, truth, rows, chosen, q_hat, settings, reps: int = 30, seed: int = 0) -> list[dict]:
    """Semi-synthetic: re-log the same contexts under logging policies with
    different overlap, draw rewards from the true outcome distributions, and
    measure each estimator's bias, spread and RMSE against the true value."""
    rng = np.random.default_rng(seed)
    true_v = float(np.nanmean(truth["margin"][rows, chosen]))
    out = []
    for eps, temp in settings:
        probs, _ = sim.logging_probs(latent, elig, rng, eps=eps, temperature=temp)
        p_target = probs[np.arange(len(rows)), chosen]
        est = {k: [] for k in ["ips", "clip_ips", "snips", "dm", "dr"]}
        ess = []
        for _ in range(reps):
            logged = sim.sample_actions(probs, rng)
            reward = sample_rewards(truth, rows, logged, rng)
            prop = probs[np.arange(len(rows)), logged]
            for k, v in point(chosen, logged, prop, reward, q_hat).items():
                est[k].append(v)
            w = (chosen == logged) / prop
            ess.append(w.sum() ** 2 / max((w**2).sum(), 1e-12))
        row = {"eps": eps, "temperature": temp, "true_value": true_v,
               "mean_target_prob": float(p_target.mean()), "min_target_prob": float(p_target.min()),
               "effective_n": float(np.mean(ess))}
        for k, v in est.items():
            v = np.array(v)
            row[k] = {"bias": float(v.mean() - true_v), "sd": float(v.std()), "rmse": float(np.sqrt(np.mean((v - true_v) ** 2)))}
        out.append(row)
    return out
