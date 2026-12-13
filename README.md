# marginal

Decides which offer and which incentive each user of a multi-product finance app should see. It optimises the incremental profit the incentive adds, not conversions, and stays under a fixed incentive budget.

A loan with ₹5,000 cashback that the user would have taken anyway costs ₹5,000 and earns nothing extra. A cashback that gets a cheap card approved for someone who then cancels inside the cooling-off window loses money. Most targeting systems rank by conversion probability, and that sends incentives to exactly those users. marginal estimates what each incentive changes, prices it with commission, approval, cancellation and redemption, and allocates the budget where it buys the most profit.

Everything runs on a simulator with planted truth, so every estimate below is graded against the real answer instead of against another model.

## Quickstart

```
uv venv -p 3.12 && uv pip install -e ".[pipeline,dev]"   # needs Java 17+ for Spark
python -m marginal.run all --users 100000                 # simulate, ingest, features, train, evaluate
uvicorn marginal.api:app --port 8000                      # serve the bundle it wrote to artifacts/
curl localhost:8000/offer/42
pytest -q
```

Kafka path instead of reading parquet: start a broker, then `python -m marginal.run ingest --source kafka --kafka localhost:9092`.

## What it decides with

For user x and action a = (product, partner, incentive arm):

```
profit(a) = P(apply|a) * P(approve) * [(1 - P(cancel|a)) * commission - r(a) * incentive]
            - P(apply|a) * (1 - P(approve)) * rejection_cost

P(apply|a) = P(apply|none) + uplift(a)
```

Uplift is measured on applications, before the lender decides, so approval risk enters once. Multiplying an uplift that already counts approved loans by P(approve) again would count it twice; `tests/test_decide.py::test_approval_counted_once` pins this. r(a) is the share of the incentive actually paid: 1 for cashback, the redemption rate for points.

The incremental profit of an incentive is profit(a) minus profit of the same offer without it. The budget caps total expected incentive paid. That is a multiple-choice knapsack: a greedy pass over each user's convex hull of (spend, profit) solves its LP relaxation, and the last slope it takes is a shadow price λ. Serving then picks argmax(profit − λ·spend) per request with no global solve.

## The simulator

100,000 users, 150 days of history: 3.36M card and UPI transactions, 5.24M app sessions, account-aggregator balances for consenting users, bureau scores (missing for thin files), and two offer impressions per user.

- **Response types**, per user and product: sure things (9.7%) buy anyway, persuadables (40.5%) buy because of the incentive, lost causes (43.2%) never buy, negative responders (6.6%) buy less when offered one.
- **Lenders and issuers** approve on their own risk models. Approval takes up to 30 days to land, so on the label day 2.9% of period-A conversions are still invisible, and the newest rows look like declines.
- **Reward abuse**: 3,007 users apply for every incentive and cancel 92% of incentivised conversions after the cashback is paid.
- **Old targeting rules** generated the logs: cashback mostly to the most active users, top-commission partner 60% of the time. That confounds incentive with engagement. A 10% slice was randomised uniformly.
- **Drift**: in period B one lender tightens approval, personal-loan need rises, gold interest falls, spend grows 30%.
- **Missing data**: 15% of users skipped declared income, 5% of session durations are lost, thin-file users have no bureau score.
- **Loyalty programs**: points engagement driven by activity, and a membership waitlist randomised across no offer, free, ₹49, ₹99 and ₹149 a month.

## Stack

| Layer | Tool | Where |
|---|---|---|
| Event ingestion | Kafka (KRaft) + Spark Structured Streaming | `marginal/stream.py` |
| Lakehouse | Delta Lake, bronze and gold tables | `marginal/pipeline.py` |
| Feature engineering | PySpark, point-in-time joins | `marginal/pipeline.py` |
| Predictive models | LightGBM with isotonic calibration | `marginal/models.py` |
| Causal inference | EconML T-, X- and DR-learners | `marginal/uplift.py` |
| Optimisation | convex-hull greedy, checked with OR-Tools SCIP and GLOP | `marginal/decide.py` |
| Off-policy evaluation | IPS, clipped IPS, SNIPS, DM, DR | `marginal/ope.py` |
| Experiment tracking | MLflow (sqlite store) | `marginal/run.py` |
| Orchestration | Airflow 3 DAG | `dags/marginal_dag.py` |
| Serving | FastAPI + prometheus_client | `marginal/api.py` |
| Deployment | Docker, Kubernetes Deployment, HPA, PDB, CronJob | `Dockerfile`, `k8s/` |
| Monitoring | Prometheus alert rules, Grafana dashboard | `monitoring/` |

Features are built for each impression from events strictly before it; `tests/test_pipeline.py` checks that an event at or after the decision time never leaks in. Training uses period A for 70% of users. Results are reported on the other 30% in period A, and on the same 30% in period B as a temporal holdout that sees the drift.

## Results

All numbers are from one run: `python -m marginal.run all --users 100000`, seed 7, on 2026-12-13, Apple M4 (10 cores, 16 GB). Values are true expected values from the simulator, per user on 30,000 held-out users, not estimates. The budget is set to what the old rules spent, ₹27.5 per user.

### Five strategies, same users, same budget

Temporal holdout (period B, after drift):

| Strategy | Net profit / user | Incremental conversions / 1k | Incentive spend / user | Cost per incremental conversion | Regret vs oracle | Spend going to abusers |
|---|---|---|---|---|---|---|
| Old targeting rules (logged) | ₹124 | 34.6 | ₹26.8 | ₹775 | ₹530 | 6.5% |
| Random | ₹153 | 34.7 | ₹31.9 | ₹918 | ₹501 | 6.5% |
| Propensity (conversion probability) | ₹330 | 21.8 | ₹24.6 | ₹1,126 | ₹324 | 41.5% |
| Uplift (incremental conversion) | ₹348 | 27.7 | ₹23.4 | ₹846 | ₹305 | 19.9% |
| **marginal (incremental profit, budgeted)** | **₹376** | 34.7 | ₹29.0 | ₹837 | ₹277 | 10.3% |
| Profit-aware uplift, no budget | ₹426 | 61.5 | ₹88.8 | ₹1,444 | ₹228 | 3.9% |
| Oracle (true outcomes, same budget) | ₹654 | 35.9 | ₹27.5 | ₹765 | 0 | 0% |

Period A holdout: marginal ₹397, uplift ₹357, propensity ₹342, random ₹153, old rules ₹133.

What this shows:

- At the same budget, marginal earns 8% more than uplift-on-conversions and 14% more than propensity targeting in the drifted period, and 3.0x the old rules.
- Propensity targeting sends 41.5% of its incentive spend to abusers: they look like the most likely converters. Ranking by profit, with a cancellation model, cuts that to about 10%.
- The unbudgeted profit policy earns more only by spending 3.2x the budget. Raising marginal's budget 4x reaches the same ₹458 (period A).
- Most of the remaining regret is product and partner choice under ticket-size noise the features cannot see, not incentive targeting. The oracle knows each user's real loan ticket.
- Realised spend runs about 5% over budget (₹29.0 vs ₹27.5) because predicted spend on chosen actions is optimistic. Serving one request at a time with the period-A shadow price lands on budget instead; see the online replay below.

### Picking the uplift learner

The learner is picked by realised profit on the period-A holdout, then checked on period B:

| Learner | Period A | Period B |
|---|---|---|
| S-learner (LightGBM with arm as a feature) | ₹397 | ₹376 |
| X-learner | ₹385 | ₹365 |
| T-learner | ₹380 | ₹362 |
| DR-learner | ₹372 | ₹358 |
| DR-learner on the randomised slice only | ₹362 | ₹345 |

The S-learner won on A and stayed ahead on B, so it serves. The DR-learner gets average effects closer to the truth (credit-card cashback: true 0.149, naive difference 0.154, DR 0.161, IPW 0.128), but its per-user ranking is noisier inside the allocator. The randomised-slice learner is unbiased by design but has a tenth of the data, and loses.

Normalised AUUC against true uplift (1 = oracle ranking, 0 = random) ranges from −0.01 (personal-loan points, where the true effect is tiny) to 0.69 (fixed-deposit points). None of the learners separates the four response types well. For credit-card cashback, the DR-learner's mean prediction is 0.13 to 0.18 for every type, while the true effects are −0.07 (negative), 0.02 (sure), 0.03 (lost) and 0.34 (persuadable). The features carry only part of what decides a user's type.

### Models

| Model | Period A AUC | Period B AUC | Notes |
|---|---|---|---|
| Apply, per product (LightGBM) | 0.642 to 0.699 | 0.640 to 0.696 | ECE 0.010 to 0.038 |
| Apply, logistic regression baseline | 0.664 to 0.704 | 0.665 to 0.697 | LightGBM does not beat it on this data |
| Approval, personal loan | 0.789 | 0.795 | |
| Approval, credit card | 0.748 | 0.779 | |
| Cancellation | 0.819 | 0.815 | mostly finds abusers |

Label maturity: credit-card approvals take up to 30 days. Counting every period-A applicant on the label day gives an approval rate of 35.3%; the true rate is 46.1%. Training only on rows whose decision window has closed gives 46.6%. Personal loans: 33.1% naive, 35.8% true, 37.0% matured.

### The approval gate is a risk control, not a guarantee

The gate drops credit offers whose predicted approval is under 0.35. On period A it cuts declines from 20.1 to 15.1 per 1,000 users for ₹5.6 of profit per user. It works on predictions, and predictions on chosen offers run high: the allocator picks the offers the model is most optimistic about. On issuer_a, chosen offers had 0.71 predicted approval and 0.51 true. When lender_a tightens in period B, its true approval on chosen offers drops from 0.73 to 0.62 while the model still says 0.82. Input features barely move (the largest PSI between training and period B is 0.015), so feature drift monitoring alone would miss it. The API exports predicted and realised approval per partner, and `ApprovalBelowPrediction` fires when realised falls under 80% of predicted.

### Online: pacing and approval feedback

Serving decides one request at a time with argmax(profit − λ·spend), and the batch numbers above assume a λ that already fits. `marginal/online.py` replays period B in time order, one day at a time. The policy only learns what has landed by the end of each day: cashback is paid at conversion and approvals land 1 to 30 days after the application. Four variants:

- **fixed λ**: the shadow price from the period-A solve, never changed (what the API does today).
- **paced**: each night, re-solve the exact allocation on the last 3 days of candidates, at the spend per user the remaining budget allows. Predicted spend is corrected per product by landed spend over the spend expected to have landed by now. The correction is per product because gold and SIPs land in 2 days and cards in 30, so a pooled ratio swings as the mix changes.
- **recalibrated**: multiply each partner's predicted approval by landed approvals over the approvals expected to have landed by now, shrunk toward 1 with 30 pseudo-applications, and apply the gate to the corrected value.
- **both**.

Period B, 30,000 users, 5 seeds for the sampled outcomes (true expected values, ranges across seeds):

| Scenario | Variant | Profit / user | Spend vs budget | Declines / 1k |
|---|---|---|---|---|
| Same budget | fixed λ | ₹374.6 | 1.00x | 17.7 |
| | paced | ₹374.1 (372.9 to 376.9) | 1.02x | 18.0 |
| | recalibrated | ₹373.8 (371.2 to 376.1) | 0.92x | 14.7 |
| | paced + recalibrated | ₹375.8 (371.6 to 379.6) | 1.01x | 15.1 |
| Budget halved from day 135 | fixed λ | ₹374.6 | 1.34x | 17.7 |
| | paced | ₹364.8 | 1.02x | 17.7 |
| | paced + recalibrated | ₹367.4 | 1.01x | 14.9 |

What it shows:

- With an unchanged budget, the period-A λ already lands on budget, and pacing changes nothing beyond noise. Its job is the case below: when the budget is cut mid-period, a fixed λ overspends by 34% and the nightly re-solve holds it to 1-2% over.
- Recalibration fixes the approval predictions the gate relies on. On chosen offers, lender_a goes from 0.82 predicted against 0.62 true to 0.58 against 0.61, and issuer_a from 0.71 against 0.51 to 0.53 against 0.51. Declines drop 15% (17.7 to 15.1 per 1k) for no loss of profit.
- Recalibration alone underspends (0.92x): lower approval means lower predicted conversions, so the same λ buys less. The two controls have to run together.

### Closing the loop in serving

The same estimators run in production, so the replay grades the code that actually runs, not a copy of it:

1. Every `/offer` response carries a `decision_id`, and the API appends the decision (action, predicted spend, raw predicted approval) to `artifacts/log/decisions-<pod>.jsonl`.
2. Partners and the payments side report back through `POST /outcome` with `applied`, `converted` (with the incentive paid) or `declined`, appended to `outcomes-<pod>.jsonl`.
3. Each night, `python -m marginal.run control --budget-total ... --period-end ...` (Airflow DAG `marginal_control`, or the `marginal-control` CronJob) computes per-product spend corrections and per-partner approval scales from what has landed, forecasts the remaining traffic from the decision rate so far, re-solves λ on the last 3 days of users, and writes `control.json` atomically.
4. The API reloads `control.json` on the next request after it changes. It applies λ and scores credit offers on the corrected approval, so the gate uses it too. It exports the scales as `marginal_approval_scale`.

`tests/test_api.py` runs this loop: serve 40 offers, report every credit application as declined, and run the job one day in (scale stays above 0.9: few approvals were due yet, so 40 declines carry little evidence) and again 40 days in (scale drops under 0.6). The API then stops offering that partner. On 23,401 decisions logged by the k6 runs against the 100k bundle, the job takes 3.0 s.

### Winner's curse: does pessimism pay?

The allocator picks what the model is most optimistic about, so predicted profit on chosen actions runs about 15% above the truth. A standard fix is to score with the mean of several fits minus κ standard deviations. Here the component models were refit on four 80% subsamples of training users (14 s), all five fits scored every action, and κ was chosen on period A:

| κ | Period A profit | Period A predicted | Period B profit | Period B spend vs budget | Period B declines / 1k |
|---|---|---|---|---|---|
| single model | ₹396.8 | n/a | ₹376.5 | 1.05x | 18.0 |
| 0 (mean of 5) | ₹398.4 | ₹459.1 | ₹378.5 | 1.09x | 12.1 |
| 0.5 | ₹397.2 | ₹455.9 | ₹377.7 | 1.11x | 11.4 |
| 1 | ₹395.3 | ₹446.9 | ₹376.9 | 1.12x | 10.6 |
| 2 | ₹373.9 | ₹412.8 | ₹360.8 | 1.11x | 8.6 |

Pessimism shrinks the optimism and the declines, but it does not pay: profit falls as κ grows, and period A picks κ = 0. Bagging alone adds about ₹2 per user while overspending more, so serving keeps the single model. An earlier version resampled with replacement and lost ₹15 per user: duplicated rows fell on both sides of the isotonic calibration split and every bootstrap model came out overconfident.

### Off-policy evaluation

Each target policy agrees with the logged action on only 4.7% to 6.4% of the 30,000 rows, and weights reach 282, so the effective sample is 619 to 981.

| Policy | True value | IPS | Clipped IPS (50) | SNIPS | DM | DR (95% CI) |
|---|---|---|---|---|---|---|
| marginal | ₹397 | ₹330 | ₹314 | ₹320 | ₹493 | ₹317 (219 to 409) |
| Uplift | ₹357 | ₹295 | ₹277 | ₹293 | ₹448 | ₹298 (209 to 414) |
| Propensity | ₹342 | ₹294 | ₹281 | ₹293 | ₹411 | ₹288 (203 to 391) |
| Random | ₹153 | ₹158 | ₹144 | ₹153 | ₹158 | ₹131 (69 to 197) |

The direct method trusts the reward model, which overrates its own choices, and overstates marginal by 24%. The importance-weighted estimators run low here, and their intervals are wide enough to overlap between policies.

Overlap study: the same 20,000 contexts re-logged 30 times under logging policies with different overlap, rewards drawn from the true distributions (true value ₹405):

| Logging policy | Effective n | IPS bias / RMSE | Clipped IPS | SNIPS | DM | DR |
|---|---|---|---|---|---|---|
| Rules, sharpened (temperature 0.5) | 197 | −47 / 107 | −82 / 99 | −50 / 114 | 87 / 87 | −60 / 127 |
| Rules as logged | 611 | −3 / 75 | −28 / 73 | −6 / 77 | 87 / 87 | −6 / 72 |
| Rules + 1% uniform | 622 | 29 / 96 | −14 / 49 | 27 / 95 | 87 / 87 | 28 / 97 |
| Rules + 10% uniform | 703 | 18 / 79 | −6 / 65 | 21 / 75 | 87 / 87 | 20 / 74 |
| Fully uniform | 778 | −3 / 67 | −3 / 67 | −3 / 63 | 87 / 87 | −2 / 61 |

As overlap shrinks, error grows for every weighted estimator. Clipping trades bias for lower variance and wins when weights are extreme. DM has the same bias whatever the logging, because it never looks at the weights.

### Optimiser check

On 3,000 users: greedy ₹1,479,547 in 0.03 s; OR-Tools GLOP LP bound ₹1,479,630 in 0.05 s; SCIP integer optimum ₹1,479,488 in 0.38 s. The greedy is 0.006% under the LP bound. It lands ₹58 above SCIP's answer because SCIP stops at its default 0.01% optimality gap. `tests/test_decide.py` checks greedy against both solvers on random instances at four budget levels.

### Loyalty programs

**Points.** The usual pitch compares points users with the platform average: they hold 14.0% more products. Against non-users the gap is 23.8%. Most of it is selection, since active users earn points by being active. A cross-fitted doubly robust ATT gives 9.1% (IPW 8.9%); the planted truth is 8.1%. Redemption count is left out of the adjustment set because it is caused by the program.

**Membership pricing.** Free membership alone does not show anyone would pay. The waitlist was randomised over five arms, about 4,900 users each, 90-day profit including fees minus value-back, against the no-offer control:

| Arm | Take-up | Incremental profit / offer (95% CI) | True |
|---|---|---|---|
| Free | 85.0% | −₹58 (−134 to 18) | −₹39 |
| ₹49 / month | 48.8% | −₹46 (−119 to 28) | ₹31 |
| ₹99 / month | 24.6% | ₹43 (−36 to 123) | ₹43 |
| ₹149 / month | 14.3% | ₹34 (−42 to 111) | ₹42 |

The test picks ₹99, which is the true best price, but every interval crosses zero at this sample size. With about 4,900 users per arm the smallest effect it can detect at 80% power is ₹105 to ₹114 per offer, and the true effects are ₹31 to ₹43. Detecting the ₹99 arm's true ₹43 against control would take about 33,000 users per arm, 7x the current sample; the ₹49 arm would take 55,000. Users that free membership moves most are not the ones who would pay: the rank correlation between estimated free-arm uplift and willingness to pay is −0.10.

## Measured vs Claimed

| Claim | Value | How measured | Date |
|---|---|---|---|
| Profit vs uplift-on-conversion, same budget | +8% (₹376 vs ₹348 per user) | period B temporal holdout, 30k users, true expected values, `python -m marginal.run all --users 100000` | 2026-12-13 |
| Profit vs propensity targeting, same budget | +14% (₹376 vs ₹330) | same run | 2026-12-13 |
| Profit vs old rules, same budget | 3.0x (₹376 vs ₹124) | same run | 2026-12-13 |
| Incentive spend to abusers | 10.3% vs 41.5% for propensity | same run | 2026-12-13 |
| Nightly control job, 23,401 logged decisions | 3.0 s | `control.run` on the k6 decision log, 100k bundle | 2026-12-13 |
| Greedy vs LP bound | 0.006% under | 3,000 users, OR-Tools GLOP | 2026-12-13 |
| Mid-period budget cut, fixed λ vs nightly re-solve | 1.34x vs 1.02x of budget | online replay of period B, 5 seeds | 2026-12-13 |
| Declines with approval recalibration | 17.7 to 15.1 per 1k, profit ₹374.6 to ₹375.8 | same replay, unchanged budget | 2026-12-13 |
| Membership users per arm for 80% power | 33,147 for ₹99 vs control (current 4,796) | observed variance, planted effect | 2026-12-13 |
| End-to-end pipeline, 100k users | 317 s wall, 2.1 GB peak RSS | `/usr/bin/time -l python -m marginal.run all --users 100000`, parquet ingest, Apple M4 | 2026-12-13 |
| Stage times | simulate 9 s, bronze 22 s, features 23 s, train 52 s (EconML 34 s, 4 extra fits 14 s), evaluate 206 s (ensemble scoring 45 s) | same run | 2026-12-13 |
| Kafka replay, 9.08M events | 350 s (about 26k msg/s, one kafka-python producer) | `python -m marginal.run ingest --source kafka`, local single broker, 4 partitions per topic | 2026-12-13 |
| Kafka to bronze Delta | 70 s for 9.08M rows, counts match raw exactly | Spark Structured Streaming, availableNow trigger | 2026-12-13 |
| /offer latency, 1 client | p50 4.3 ms, p95 4.6 ms, p99 5.3 ms, 227 req/s | `k6 run -e VUS=1 -e ITER=3000 scripts/offer.k6.js`, 1 uvicorn worker, local | 2026-12-13 |
| /offer under load, 16 clients | p50 64 ms, p95 86 to 88 ms, p99 103 to 106 ms, 243 to 246 req/s, 0 errors | `k6 run -e VUS=16 -e ITER=10000 scripts/offer.k6.js`, 1 worker, two runs | 2026-12-13 |

One earlier 16-client k6 run had a single request stall until k6's 10-minute limit; it did not reproduce in two reruns with a 5 s request timeout, and the cause is not known.

Decision logging and approval repricing added about 0.5 ms per request (p50 was 3.8 ms and 251 req/s before them). Single-request scoring was 2.6 ms in process before that change. Before the model calls were batched (one stacked predict per model instead of 44 small ones, identical outputs), the same 1-client test gave p50 57 ms and 17 req/s.

## Status

Works and tested: the simulator, Kafka and parquet ingest, Spark features, all models, the five-strategy benchmark, OPE and the overlap study, the program analyses, the API with metrics, the serving feedback loop, the Airflow DAGs (`airflow dags test` passes all six retrain tasks on 5k users; the control DAG is parsed and registered), the k8s manifests (`kubeconform -strict` passes on all 7 resources) and the Prometheus rules (`promtool` passes). 17 tests.

Not done or known weak:

- The Docker image and k8s manifests are validated but have not been run on a cluster; there is no Docker on the build machine.
- Prometheus counters are per process, so the image runs one uvicorn worker per pod and the HPA scales pods.
- The feedback loop has run on synthetic outcomes in tests and on k6 traffic, never on real partner callbacks. The traffic forecast assumes a steady decision rate, so a launch-day spike would make it overestimate remaining traffic until the rate settles.
- Decision logs are append-only JSONL files on a shared volume. At real volume they belong on a Kafka topic, consumed by the control job.
- Predicted profit on chosen actions still runs about 15% high. Pessimistic scoring did not fix that profitably here (see above).
- LightGBM does not beat logistic regression on apply prediction here.
- The pipeline image used by the CronJob is not written; the CronJob assumes it.
