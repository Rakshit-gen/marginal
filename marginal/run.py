"""Pipeline stages. Airflow runs them one by one; `all` runs them in order.

    python -m marginal.run all --users 100000
    python -m marginal.run simulate|ingest|features|train|evaluate --data data
    python -m marginal.run control --budget-total 2750000 --period-end 2026-12-31

Every number in reports/results.json is written by `evaluate`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from marginal import decide, online, ope, pipeline, programs, sim, uplift
from marginal import models as M
from marginal.sim import ACTIONS, CREDIT, NONE_OF, PRODUCTS, TYPES

ROOT = Path(__file__).resolve().parent.parent
BOOTSTRAPS = 4  # extra component-model fits on 80% subsamples (with replacement, duplicates
# straddle the isotonic calibration split and the models come out overconfident)
KAPPAS = [0.0, 0.5, 1.0, 2.0]


def _timed(timings: dict, name: str, fn, *a, **kw):
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    timings[name] = round(time.perf_counter() - t0, 2)
    print(f"[{name}] {timings[name]}s", flush=True)
    return out


# ------------------------------------------------------------------ stages

def stage_simulate(args) -> dict:
    if args.data.exists():
        shutil.rmtree(args.data)
    stats = sim.simulate(sim.Config(n_users=args.users, seed=args.seed), args.data)
    (args.data / "sim_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def stage_ingest(args) -> dict:
    """Bronze Delta tables, from Kafka (--source kafka) or straight from parquet."""
    if args.source == "kafka":
        from marginal import stream

        out = stream.ingest(args.data, bootstrap=args.kafka)
        (args.data / "ingest_stats.json").write_text(json.dumps(out, indent=2))
        return out
    spark = pipeline.spark_session()
    pipeline.load_bronze(spark, args.data)
    spark.stop()
    return {"source": "parquet"}


def stage_features(args) -> dict:
    spark = pipeline.spark_session()
    out = pipeline.run(args.data, spark)
    spark.stop()
    return out


def load_frame(data: Path) -> pd.DataFrame:
    imps = pd.read_parquet(data / "raw" / "impressions.parquet")
    feats = pipeline.load(data, "train_features").rename(columns={"key": "impression_id"})
    return imps.merge(feats.drop(columns=["user_id"]), on="impression_id").sort_values("impression_id").reset_index(drop=True)


def split(df: pd.DataFrame):
    """Train on every logged round up to period A for 70% of users (older rounds
    triple the rows the response models see); hold out the other 30% in A and B."""
    held = (df["user_id"] % 10) >= 7
    a, b = df["period"] == "A", df["period"] == "B"
    train = (a | df["period"].str.startswith("H")) & ~held
    return (df[train].reset_index(drop=True), df[a & held].reset_index(drop=True), df[b & held].reset_index(drop=True))


def stage_train(args) -> dict:
    df = load_frame(args.data)
    train, _, _ = split(df)
    cfg = sim.Config()
    t: dict = {}
    models, diag = _timed(t, "train_component_models", M.fit_all, train, cfg.label_day)
    learned = _timed(t, "train_uplift_econml", uplift.fit_all, train, PRODUCTS)
    boot = _timed(t, "train_bootstrap_models", lambda: [
        M.fit_all(train.sample(frac=0.8, random_state=s), cfg.label_day, seed=s)[0]
        for s in range(1, BOOTSTRAPS + 1)])
    art = args.data.parent / "artifacts"
    art.mkdir(exist_ok=True)
    joblib.dump({"models": models, "uplift": learned, "diag": diag, "bootstrap": boot}, art / "trained.joblib")
    (art / "train_timings.json").write_text(json.dumps(t))
    return {"rows": len(train), **t}


# ------------------------------------------------------------ evaluation

def policy_truth(choice: np.ndarray, truth: dict, rows: np.ndarray, types: pd.DataFrame | None = None) -> dict:
    """True outcomes of a set of choices on the given impression rows."""
    k = choice
    profit = truth["margin"][rows, k].astype(float)
    p_conv = truth["p_conv"][rows, k].astype(float)
    spend = (p_conv * truth["redeem"][rows, k] * truth["face"][rows, k]).astype(float)
    base_conv = truth["p_conv"][rows, NONE_OF[k]].astype(float)
    inc_conv = p_conv - base_conv
    out = {
        "net_profit_per_user": float(np.nanmean(profit)),
        "incentive_spend_per_user": float(spend.mean()),
        "conversions_per_1k": float(p_conv.mean() * 1000),
        "incremental_conversions_per_1k": float(inc_conv.mean() * 1000),
        "cost_per_incremental_conversion": float(spend.sum() / inc_conv.sum()) if inc_conv.sum() > 0 else None,
        "spend_to_sure_things_share": float((base_conv * truth["redeem"][rows, k] * truth["face"][rows, k]).sum() / spend.sum()) if spend.sum() > 0 else 0.0,
        "credit_offer_share": float(np.isin([ACTIONS[a][0] for a in k], list(CREDIT)).mean()),
        "declines_per_1k": float(np.mean(truth["p_apply"][rows, k] - p_conv) * 1000),
        "incentive_share": float(np.mean([ACTIONS[a][2] != "none" for a in k])),
    }
    if types is not None:
        prod = np.array([ACTIONS[a][0] for a in k])
        t = np.array([("abuser" if types["abuser"].iat[i] else types[f"type_{prod[i]}"].iat[i]) for i in range(len(k))])
        out["spend_by_type"] = {ty: float(spend[t == ty].sum() / max(spend.sum(), 1e-9)) for ty in TYPES + ["abuser"]}
    return out


def regret_decomposition(sc: decide.Scores, truth: dict, rows: np.ndarray, budget: float, gate: float) -> dict:
    """True profit regained by replacing each predicted component with the truth."""
    T = {"apply": truth["p_apply"][rows], "approve": truth["p_approve"][rows], "keep": truth["p_keep"][rows],
         "rev": truth["rev"][rows], "cost": truth["redeem"][rows] * truth["face"][rows]}
    P = {"apply": sc.p_apply, "approve": sc.p_approve, "keep": sc.keep, "rev": sc.rev, "cost": sc.cost}
    credit = np.array([a[0] in CREDIT for a in ACTIONS])

    def value(true_keys) -> float:
        c = {k: (T if k in true_keys else P)[k].astype(float) for k in P}
        conv = c["apply"] * c["approve"]
        profit = conv * (c["keep"] * c["rev"] - c["cost"]) - c["apply"] * (1 - c["approve"]) * sim.REJECTION_PENALTY
        ok = sc.ok & ~(credit & (c["approve"] < gate))
        ch = decide.allocate(np.where(ok, profit, -np.inf), conv * c["cost"], budget).choice
        return policy_truth(ch, truth, rows)["net_profit_per_user"]

    base = value(set())
    return {"model": base, **{f"true_{k}": value({k}) - base for k in P}, "all_true": value(set(P)) - base}


def five_policies(sc: decide.Scores, budget: float) -> dict:
    al = decide.policy_marginal(sc, budget)
    return {
        "random": decide.policy_random(sc, budget),
        "propensity": decide.policy_propensity(sc, budget),
        "uplift_conversion": decide.policy_uplift_conversion(sc, budget),
        "profit_uplift_unbudgeted": decide.policy_profit_uplift(sc),
        "marginal": al.choice,
    }, al


def oracle(test: pd.DataFrame, truth: dict, rows: np.ndarray, budget: float) -> np.ndarray:
    t_m = truth["margin"][rows].astype(float)
    t_s = (truth["p_conv"][rows] * truth["redeem"][rows] * truth["face"][rows]).astype(float)
    ok = decide.allowed(test, np.ones_like(t_m), 0.0, 0.0) & np.isfinite(t_m)
    return decide.allocate(np.where(ok, t_m, -np.inf), t_s, budget).choice


def stage_evaluate(args) -> dict:
    data, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    t: dict = {}
    df = load_frame(data)
    train, hold_a, hold_b = split(df)
    truth = dict(np.load(data / "truth" / "impressions.npz"))
    latent = pd.read_parquet(data / "truth" / "latent.parquet")
    art = joblib.load(data.parent / "artifacts" / "trained.joblib")
    models, learned = art["models"], art["uplift"]
    res: dict = {"approval_label_bias": art["diag"]["approval_label_bias"]}

    res["models"] = {"period_A_holdout": _timed(t, "eval_models_A", M.evaluate, models, hold_a, train),
                     "period_B_temporal": _timed(t, "eval_models_B", M.evaluate, models, hold_b, train)}

    # true application uplift per row: (rows, products, [points, cashback])
    first = [ACTIONS.index((p, sim.PARTNERS[p][0][0] if p in sim.PARTNERS else "platform", "none")) for p in PRODUCTS]
    pa = truth["p_apply"]
    true_tau = np.stack([np.stack([pa[:, f + 1] - pa[:, f], pa[:, f + 2] - pa[:, f]], axis=1) for f in first], axis=1)

    def types_for(d):
        lat = latent.set_index("user_id").loc[d["user_id"]].reset_index()
        return lat, np.stack([lat[f"type_{p}"].to_numpy() for p in PRODUCTS], axis=1)

    lat_a, ty_a = types_for(hold_a)
    lat_b, ty_b = types_for(hold_b)
    res["uplift"] = {
        "period_A_holdout": _timed(t, "eval_uplift_A", uplift.evaluate, learned, hold_a, true_tau[hold_a["impression_id"].to_numpy()], ty_a, PRODUCTS),
        "period_B_temporal": _timed(t, "eval_uplift_B", uplift.evaluate, learned, hold_b, true_tau[hold_b["impression_id"].to_numpy()], ty_b, PRODUCTS),
    }

    rows_a, rows_b = hold_a["impression_id"].to_numpy(), hold_b["impression_id"].to_numpy()
    logged_a = hold_a["action"].to_numpy()
    budget_pu = policy_truth(logged_a, truth, rows_a)["incentive_spend_per_user"]  # same spend as the old system
    res["config"] = {"users": args.users, "seed": args.seed, "gate": args.gate, "cooldown_days": args.cooldown,
                     "budget_per_user": budget_pu, "train_rows": len(train), "holdout_A_rows": len(hold_a),
                     "holdout_B_rows": len(hold_b)}

    # ---- the five strategies, on identical users, both holdouts
    # ---- choose the uplift learner on holdout A by realised profit; B stays untouched for testing
    def up(L):
        return None if L == "s" else learned

    sel = {}
    for per, d, rows in [("period_A_holdout", hold_a, rows_a), ("period_B_temporal", hold_b, rows_b)]:
        sel[per] = {}
        for L in ["s", "t", "x", "dr", "dr_rct"]:
            sc = decide.score(d, models, up(L), L, args.gate, args.cooldown)
            sel[per][L] = policy_truth(decide.allocate(sc.profit, sc.spend, budget_pu * len(d)).choice, truth, rows)["net_profit_per_user"]
    best = max(sel["period_A_holdout"], key=sel["period_A_holdout"].get)
    res["learner_selection"] = {"chosen_on_period_A": best, "profit_per_user": sel}
    res["config"]["learner"] = best

    res["policies"] = {}
    for name, d, rows, lat in [("period_A_holdout", hold_a, rows_a, lat_a), ("period_B_temporal", hold_b, rows_b, lat_b)]:
        budget = budget_pu * len(d)
        sc = _timed(t, f"score_{name}", decide.score, d, models, up(best), best, args.gate, args.cooldown)
        pols, al = _timed(t, f"policies_{name}", five_policies, sc, budget)
        pols["logged_rules"] = d["action"].to_numpy()
        orc = _timed(t, f"oracle_{name}", oracle, d, truth, rows, budget)
        o_profit = policy_truth(orc, truth, rows)["net_profit_per_user"]
        block = {}
        for pn, ch in {**pols, "oracle": orc}.items():
            r = policy_truth(ch, truth, rows, lat)
            r["regret_per_user"] = o_profit - r["net_profit_per_user"]
            block[pn] = r
        block["marginal"]["lambda"] = al.lam
        # approval gate as a risk control: predicted vs realised approval on chosen credit offers
        ch = al.choice
        credit = np.isin([ACTIONS[a][0] for a in ch], list(CREDIT))
        mon = {}
        for p in CREDIT:
            for q, _, _ in sim.PARTNERS[p]:
                s = np.array([ACTIONS[a][0] == p and ACTIONS[a][1] == q for a in ch])
                if s.sum() >= 20:
                    mon[q] = {"offers": int(s.sum()), "predicted_approval": float(sc.p_approve[s, ch[s]].mean()),
                              "true_approval": float(truth["p_approve"][rows[s], ch[s]].mean())}
        block["approval_monitor"] = {"credit_offer_share": float(credit.mean()), "by_partner": mon}
        res["policies"][name] = block
        if name == "period_A_holdout":
            sc_a, al_a, pols_a = sc, al, pols

    # ---- where the regret comes from: swap one predicted component for the truth,
    # re-allocate at the same budget, and see how much true profit comes back
    res["regret_decomposition"] = {}
    for name, d, rows in [("period_A_holdout", hold_a, rows_a), ("period_B_temporal", hold_b, rows_b)]:
        sc = sc_a if name == "period_A_holdout" else decide.score(d, models, up(best), best, args.gate, args.cooldown)
        res["regret_decomposition"][name] = regret_decomposition(sc, truth, rows, budget_pu * len(d), args.gate)

    # ---- winner's curse: score with every bootstrap fit, allocate on mean - kappa * sd.
    # kappa is picked on period A, then tested on period B.
    ens = [models] + art.get("bootstrap", [])
    res["pessimistic"] = {}
    for name, d, rows in [("period_A_holdout", hold_a, rows_a), ("period_B_temporal", hold_b, rows_b)]:
        scs = _timed(t, f"ensemble_score_{name}", lambda d=d: [decide.score(d, m, up(best), best, args.gate, args.cooldown) for m in ens])
        ok = np.isfinite(scs[0].profit)
        P = np.stack([np.where(ok, s.profit, 0.0) for s in scs])
        mean, sd, spend = P.mean(0), P.std(0, ddof=1), np.mean([s.spend for s in scs], axis=0)
        block = {"models": len(ens), "mean_profit_sd_on_chosen": None}
        for kap in KAPPAS:
            al = decide.allocate(np.where(ok, mean - kap * sd, -np.inf), spend, budget_pu * len(d))
            r = policy_truth(al.choice, truth, rows)
            idx = np.arange(len(d))
            block[f"kappa_{kap}"] = {"profit": r["net_profit_per_user"], "spend": r["incentive_spend_per_user"],
                                     "spend_vs_budget": r["incentive_spend_per_user"] / budget_pu,
                                     "predicted_profit": float(mean[idx, al.choice].mean()),
                                     "declines_per_1k": r["declines_per_1k"]}
            if kap == 0.0:
                block["mean_profit_sd_on_chosen"] = float(sd[idx, al.choice].mean())
        res["pessimistic"][name] = block
    pa = res["pessimistic"]["period_A_holdout"]
    res["pessimistic"]["kappa_chosen_on_A"] = max(KAPPAS, key=lambda k: pa[f"kappa_{k}"]["profit"])

    # ---- online replay of period B: decisions day by day, outcomes landing late
    sc_b = decide.score(hold_b, models, up(best), best, args.gate, args.cooldown)
    day_b = ((hold_b["ts"] - sim.Config().start).dt.total_seconds() / 86400).to_numpy()
    res["online_B"] = {}
    for scen, cut in [("same_budget", None), ("budget_halved_from_day_135", (135.0, 0.5))]:
        res["online_B"][scen] = {}
        for vname, pace, recal in [("fixed_lambda", False, False), ("paced", True, False), ("recalibrated", False, True),
                                   ("paced_recalibrated", True, True)]:
            runs = [online.replay(sc_b, day_b, truth, rows_b, budget_pu, al_a.lam, args.gate, pace, recal, cut=cut, seed=s)
                    for s in range(5)]
            r = {k: float(np.mean([x[k] for x in runs])) for k in ("net_profit_per_user", "incentive_spend_per_user",
                                                                    "spend_vs_budget", "declines_per_1k", "lambda_end")}
            r["profit_range"] = [min(x["net_profit_per_user"] for x in runs), max(x["net_profit_per_user"] for x in runs)]
            r["approval_by_partner_seed0"] = runs[0]["approval_by_partner"]
            res["online_B"][scen][vname] = r
    res["online_B"]["batch_allocation"] = res["policies"]["period_B_temporal"]["marginal"]["net_profit_per_user"]

    # ---- learner and knob sweeps, period A holdout
    budget_a = budget_pu * len(hold_a)
    sweep = {}
    for g in [0.0, 0.2, 0.35, 0.5, 0.65]:
        sc = decide.score(hold_a, models, up(best), best, g, args.cooldown)
        r = policy_truth(decide.allocate(sc.profit, sc.spend, budget_a).choice, truth, rows_a)
        sweep[f"gate_{g}"] = {"profit": r["net_profit_per_user"], "declines_per_1k": r["declines_per_1k"]}
    for mult in [0.0, 0.5, 1.0, 2.0, 4.0]:
        r = policy_truth(decide.allocate(sc_a.profit, sc_a.spend, budget_a * mult).choice, truth, rows_a)
        sweep[f"budget_x{mult}"] = {"profit": r["net_profit_per_user"], "spend": r["incentive_spend_per_user"],
                                    "cpi": r["cost_per_incremental_conversion"]}
    res["sweeps"] = sweep

    # ---- solver check: greedy vs OR-Tools on a sample
    sub = np.random.default_rng(0).choice(len(hold_a), size=min(3000, len(hold_a)), replace=False)
    pm, sp = sc_a.profit[sub], sc_a.spend[sub]
    b = budget_a * len(sub) / len(hold_a)
    t0 = time.perf_counter()
    g = decide.allocate(pm, sp, b)
    g_s = time.perf_counter() - t0
    res["solver_check"] = {"rows": len(sub), "greedy": g.profit, "greedy_seconds": g_s,
                           "scip_mip": decide.solve_ortools(pm, sp, b, integer=True),
                           "glop_lp": decide.solve_ortools(pm, sp, b, integer=False)}

    # ---- OPE on the logged period-A holdout, and the overlap study
    q_hat = np.where(np.isfinite(sc_a.profit), sc_a.profit, 0.0)
    reward, prop = hold_a["margin"].to_numpy(), hold_a["propensity"].to_numpy()
    res["ope"] = {}
    for pn, ch in pols_a.items():
        if pn == "logged_rules":
            continue
        r = ope.estimates(ch, logged_a, prop, reward, q_hat, boot=200)
        r["true_value"] = policy_truth(ch, truth, rows_a)["net_profit_per_user"]
        res["ope"][pn] = r
    sub = np.random.default_rng(1).choice(len(hold_a), size=min(20000, len(hold_a)), replace=False)
    lat_sub = lat_a.iloc[sub].reset_index(drop=True)
    res["overlap_study"] = _timed(t, "overlap_study", ope.overlap_study, lat_sub, sim.eligible_mask(lat_sub), truth,
                                  rows_a[sub], al_a.choice[sub], q_hat[sub],
                                  [(0.0, 0.5), (0.0, 1.0), (0.01, 1.0), (0.1, 1.0), (1.0, 1.0)], reps=30)

    # ---- drift between training and the temporal holdout
    drift_cols = ["spend_90d", "gold_share_90d", "txn_cnt_30d", "sessions_30d", "balance_avg", "failed_rate_90d"]
    ref = {c: M.psi_reference(train[c].to_numpy(float)) for c in drift_cols}
    res["drift_psi"] = {c: M.psi(ref[c], hold_b[c].to_numpy(float)) for c in drift_cols}

    # ---- loyalty programs
    prog = pd.read_parquet(data / "raw" / "programs.parquet")
    prog_truth = pd.read_parquet(data / "truth" / "programs.parquet")
    sf = pipeline.load(data, "score_features").drop(columns=["key", "as_of"])
    res["programs"] = {"points": _timed(t, "points", programs.points_analysis, prog, prog_truth, sf),
                       "membership": _timed(t, "membership", programs.membership_analysis, prog, prog_truth, sf)}

    # ---- serving bundle
    bundle = data.parent / "artifacts"
    joblib.dump({"models": models, "uplift": None if best == "s" else {k: v for k, v in learned.items() if k[1] == best},
                 "learner": best, "lambda": al_a.lam,
                 "gate": args.gate, "cooldown": args.cooldown, "budget_per_user": budget_pu, "psi_reference": ref},
                bundle / "bundle.joblib")
    pipeline.load(data, "score_features").to_parquet(bundle / "score_features.parquet", index=False)

    res["data"] = json.loads((data / "sim_stats.json").read_text())
    res["timings_s"] = t
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    return res


def log_mlflow(res: dict, out: Path, timings: dict) -> None:
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(out.parent / 'mlflow.db').resolve()}")
    mlflow.set_experiment("marginal")
    with mlflow.start_run(run_name=f"users={res['config']['users']}"):
        mlflow.log_params(res["config"])
        for period, r in res["models"].items():
            for p, v in r["response"].items():
                mlflow.log_metric(f"{period}.response_auc.{p}", v["lightgbm"]["auc"])
        for period, r in res["uplift"].items():
            for k, v in r.items():
                mlflow.log_metric(f"{period}.auuc_dr.{k.replace(':', '.')}", v["dr"]["auuc_norm"])
        for period, block in res["policies"].items():
            for pn, v in block.items():
                if "net_profit_per_user" in v:
                    mlflow.log_metric(f"{period}.profit.{pn}", v["net_profit_per_user"])
        for k, v in timings.items():
            mlflow.log_metric(f"seconds.{k}", v)
        mlflow.log_artifact(str(out / "results.json"))


def stage_control(args) -> dict:
    """Nightly: decision and outcome logs -> control.json (lambda, approval scales)."""
    from marginal import control

    if args.budget_total is None or args.period_end is None:
        raise SystemExit("control needs --budget-total and --period-end")
    return control.run(args.data.parent / "artifacts", args.budget_total, datetime.fromisoformat(args.period_end))


STAGES = {"simulate": stage_simulate, "ingest": stage_ingest, "features": stage_features,
          "train": stage_train, "evaluate": stage_evaluate, "control": stage_control}
PIPELINE = ["simulate", "ingest", "features", "train", "evaluate"]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--users", type=int, default=100_000)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gate", type=float, default=0.35)
    ap.add_argument("--cooldown", type=float, default=14.0)
    ap.add_argument("--source", choices=["parquet", "kafka"], default="parquet")
    ap.add_argument("--kafka", default="localhost:9092")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--budget-total", type=float, help="control: incentive budget for the period, rupees")
    ap.add_argument("--period-end", help="control: end of the budget period, ISO date")
    args = ap.parse_args(argv)
    timings: dict = {}
    names = PIPELINE if args.stage == "all" else [args.stage]
    res = {}
    for n in names:
        res = _timed(timings, f"stage_{n}", STAGES[n], args)
    if args.stage in ("all", "evaluate"):
        res["timings_s"].update(timings)
        tt = args.data.parent / "artifacts" / "train_timings.json"
        if tt.exists():
            res["timings_s"].update(json.loads(tt.read_text()))
        (args.out / "results.json").write_text(json.dumps(res, indent=2, default=float))
        if not args.no_mlflow:
            log_mlflow(res, args.out, res["timings_s"])
    return res


if __name__ == "__main__":
    main()
