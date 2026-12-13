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

100,000 users, 150 days of history: 3.36M card and UPI transactions, 5.24M app sessions, account-aggregator balances for consenting users, bureau scores (missing for thin files), and four offer impressions per user: two older rounds (days 50 to 70 and 70 to 90), period A and period B.

- **Response types**, per user and product: sure things (9.7%) buy anyway, persuadables (40.5%) buy because of the incentive, lost causes (43.2%) never buy, negative responders (6.6%) buy less when offered one.
- **Lenders and issuers** approve on their own risk models. Approval takes up to 30 days to land, so on the label day 3.4% of period-A conversions are still invisible, and the newest rows look like declines.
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

Features are built for each impression from events strictly before it; `tests/test_pipeline.py` checks that an event at or after the decision time never leaks in. Training uses every logged round up to period A for 70% of users. Results are reported on the other 30% in period A, and on the same 30% in period B as a temporal holdout that sees the drift.

The features include each user's own response history from earlier offer rounds: offers and applications per product, with and without an incentive, and the application rate under each. An application counts once it is 2 days old, a lender decline once the decision has landed. `tests/test_pipeline.py::test_offer_history_counts_only_visible_responses` checks both cut-offs.

## Results

All numbers are from one run: `python -m marginal.run all --users 100000`, seed 7, on 2026-12-14 (the regret breakdown is from `python -m marginal.run evaluate` on the same data and models, which reproduced every other number), Apple M4 (10 cores, 16 GB). Values are true expected values from the simulator, per user on 30,000 held-out users, not estimates. The budget is set to what the old rules spent, ₹27.0 per user.

### Five strategies, same users, same budget

Temporal holdout (period B, after drift):

| Strategy | Net profit / user | Incremental conversions / 1k | Incentive spend / user | Cost per incremental conversion | Regret vs oracle | Spend going to abusers |
|---|---|---|---|---|---|---|
| Old targeting rules (logged) | ₹130 | 35.0 | ₹27.1 | ₹774 | ₹522 | 7.2% |
| Random | ₹155 | 30.8 | ₹30.3 | ₹983 | ₹497 | 6.2% |
| Propensity (conversion probability) | ₹374 | 10.3 | ₹26.8 | ₹2,601 | ₹279 | 8.9% |
| Uplift (incremental conversion) | ₹385 | 25.6 | ₹24.8 | ₹970 | ₹267 | 25.4% |
| **marginal (incremental profit, budgeted)** | **₹429** | 33.0 | ₹28.2 | ₹853 | ₹223 | 8.3% |
| Profit-aware uplift, no budget | ₹495 | 68.2 | ₹126.5 | ₹1,854 | ₹157 | 2.5% |
| Oracle (true outcomes, same budget) | ₹652 | 35.4 | ₹27.0 | ₹763 | 0 | 0% |

Period A holdout: marginal ₹423, uplift ₹376, propensity ₹363, random ₹158, old rules ₹130.

What this shows:

- At the same budget, marginal earns 11% more than uplift-on-conversions and 15% more than propensity targeting in the drifted period, and 3.3x the old rules.
- Uplift-on-conversions sends a quarter of its incentive spend to abusers: they apply for every incentive, so they look persuadable. Ranking by profit, with a cancellation model, cuts that to 0.2% in period A and 8.3% in period B.
- Propensity targeting buys almost nothing extra: 10.3 incremental conversions per 1,000 users at ₹2,601 each. It spends on people who would convert anyway.
- The unbudgeted profit policy earns more only by spending 4.7x the budget. Raising marginal's budget 4x gets within ₹6 of it (period A: ₹484 vs ₹489).
- Realised spend runs 4% over budget (₹28.2 vs ₹27.0) because predicted spend on chosen actions is optimistic. The nightly control job below holds spend to budget when that matters.

### Where the regret comes from

marginal still leaves ₹223 per user on the table against the oracle. To see which prediction costs the most, swap one predicted component for the truth, re-allocate at the same budget, and measure what comes back:

| Swapped for the truth | Period A | Period B |
|---|---|---|
| Apply probability (includes the uplift) | +₹167.0 | +₹163.1 |
| Approval | +₹16.9 | +₹28.1 |
| Cancellation | −₹0.1 | +₹5.7 |
| Commission (loan ticket size) | +₹3.6 | +₹6.6 |
| Incentive cost (redemption) | −₹12.2 | −₹9.9 |
| Everything | +₹202.6 | +₹216.7 |

Almost all of it is the apply model, meaning who responds to which incentive. Ticket size is worth ₹4 to ₹7. Swapping cost alone makes things worse, because a true cost next to an optimistic predicted apply rate removes the accidental caution the predicted cost added. Approval matters more in period B, where a lender tightens.

### Response history

The apply model's gap is the user's hidden response type: sure thing, persuadable, lost cause or negative responder, per product. Spend and session features only hint at it. How a user answered earlier offers is direct evidence. Ablation on the same data and budget (`python -m marginal.ablation`, S-learner):

| Features and training rows | Period A | Period B |
|---|---|---|
| No response history, period A rows only | ₹379.7 | ₹366.9 |
| With response history, period A rows only | ₹394.7 | ₹398.2 |
| With response history, trained on all earlier rounds too | ₹422.8 | ₹428.8 |
| No history, but the true response types given as features (ceiling) | ₹521.7 | ₹517.9 |

History features add ₹15 in period A and ₹31 in period B, where the older rounds have had longer to reveal each user. Training on the older rounds as well triples the rows and adds another ₹28 to ₹31. Together they close about 40% of the gap to the true-type ceiling in period B. Apply AUC went from 0.64 to 0.70 without history to 0.71 to 0.76 with it.

### Picking the uplift learner

The learner is picked by realised profit on the period-A holdout, then checked on period B:

| Learner | Period A | Period B |
|---|---|---|
| S-learner (LightGBM with arm as a feature) | ₹423 | ₹429 |
| X-learner | ₹414 | ₹420 |
| DR-learner | ₹409 | ₹412 |
| T-learner | ₹409 | ₹416 |
| DR-learner on the randomised slice only | ₹389 | ₹393 |

The S-learner won on A and stayed ahead on B, so it serves. The DR-learner gets average effects close to the truth (credit-card cashback: true 0.142, naive difference 0.138, DR 0.143, IPW 0.120), but its per-user ranking is noisier inside the allocator. The randomised-slice learner is unbiased by design but has a tenth of the data, and loses.

Normalised AUUC against true uplift (1 = oracle ranking, 0 = random) ranges from 0.03 (personal-loan points, where the true effect is tiny) to 0.67 (fixed-deposit points). The causal learners still do not separate the four response types: for credit-card cashback the DR-learner's mean prediction is 0.14 to 0.15 for every type, while the true effects are −0.06 (negative), 0.02 (sure), 0.03 (lost) and 0.31 (persuadable). The S-learner's apply model gets more out of the history features, which is why it wins.

### Models

| Model | Period A AUC | Period B AUC | Notes |
|---|---|---|---|
| Apply, per product (LightGBM) | 0.712 to 0.737 | 0.724 to 0.757 | ECE 0.009 to 0.030 |
| Apply, logistic regression baseline | 0.703 to 0.726 | 0.731 to 0.753 | within 0.011 of LightGBM; ahead on insurance and gold in period B |
| Approval, personal loan | 0.833 | 0.807 | |
| Approval, credit card | 0.793 | 0.829 | |
| Cancellation | 0.813 | 0.833 | mostly finds abusers |

Label maturity: credit-card approvals take up to 30 days. Counting every training applicant on the label day gives an approval rate of 42.3%; the true rate is 46.1%. Training only on rows whose decision window has closed gives 45.9%. Personal loans: 34.4% naive, 35.9% true, 35.9% matured. The naive bias is smaller than with period A alone because the older rounds have fully matured.

### The approval gate is a risk control, not a guarantee

The gate drops credit offers whose predicted approval is under 0.35. On period A it cuts declines from 19.8 to 17.2 per 1,000 users for ₹2.5 of profit per user. It works on predictions, and predictions on chosen offers run high: the allocator picks the offers the model is most optimistic about. On issuer_a, chosen offers had 0.73 predicted approval and 0.64 true. When lender_a tightens in period B, its true approval on chosen offers drops from 0.76 to 0.66 while the model still says 0.81. Input features barely move (the largest PSI between training and period B is 0.045), so feature drift monitoring alone would miss it. The API exports predicted and realised approval per partner, and `ApprovalBelowPrediction` fires when realised falls under 80% of predicted.

### Online: pacing and approval feedback

Serving decides one request at a time with argmax(profit − λ·spend), and the batch numbers above assume a λ that already fits. `marginal/online.py` replays period B in time order, one day at a time. The policy only learns what has landed by the end of each day: cashback is paid at conversion and approvals land 1 to 30 days after the application. Four variants:

- **fixed λ**: the shadow price from the period-A solve, never changed.
- **paced**: each night, re-solve the exact allocation on the last 3 days of candidates, at the spend per user the remaining budget allows. Predicted spend is corrected per product by landed spend over the spend expected to have landed by now. The correction is per product because gold and SIPs land in 2 days and cards in 30, so a pooled ratio swings as the mix changes.
- **recalibrated**: multiply each partner's predicted approval by landed approvals over the approvals expected to have landed by now, shrunk toward 1 with 30 pseudo-applications, and apply the gate to the corrected value.
- **both**.

Period B, 30,000 users, 5 seeds for the sampled outcomes (true expected values, ranges across seeds):

| Scenario | Variant | Profit / user | Spend vs budget | Declines / 1k |
|---|---|---|---|---|
| Same budget | fixed λ | ₹427.9 | 1.03x | 20.8 |
| | paced | ₹426.3 (423.9 to 427.8) | 1.01x | 20.8 |
| | recalibrated | ₹428.1 (426.4 to 431.1) | 0.97x | 18.5 |
| | paced + recalibrated | ₹429.8 (426.0 to 433.7) | 1.02x | 18.6 |
| Budget halved from day 135 | fixed λ | ₹427.9 | 1.37x | 20.8 |
| | paced | ₹416.1 | 1.02x | 20.5 |
| | paced + recalibrated | ₹419.1 | 1.03x | 18.5 |

What it shows:

- With an unchanged budget, the period-A λ lands 3% over, and pacing changes profit by no more than the seed noise. Its job is the case below: when the budget is cut mid-period, a fixed λ overspends by 37% and the nightly re-solve holds it to 2-3% over.
- Recalibration fixes the approval predictions the gate relies on. On chosen offers, lender_a goes from 0.81 predicted against 0.66 true to 0.69 against 0.69, and issuer_b from 0.58 against 0.46 to 0.57 against 0.50. Declines drop 11% (20.8 to 18.6 per 1k) with no loss of profit.
- Recalibration alone underspends (0.97x): lower approval means lower predicted conversions, so the same λ buys less. The two controls have to run together.

### Closing the loop in serving

The same estimators run in production, so the replay grades the code that actually runs, not a copy of it:

1. Every `/offer` response carries a `decision_id`, and the API appends the decision (action, predicted spend, raw predicted approval) to `artifacts/log/decisions-<pod>.jsonl`.
2. Partners and the payments side report back through `POST /outcome` with `applied`, `converted` (with the incentive paid) or `declined`, appended to `outcomes-<pod>.jsonl`.
3. Each night, `python -m marginal.run control --budget-total ... --period-end ...` (Airflow DAG `marginal_control`, or the `marginal-control` CronJob) computes per-product spend corrections and per-partner approval scales from what has landed, forecasts the remaining traffic from the decision rate so far, re-solves λ on the last 3 days of users, and writes `control.json` atomically.
4. The API reloads `control.json` on the next request after it changes. It applies λ and scores credit offers on the corrected approval, so the gate uses it too. It exports the scales as `marginal_approval_scale`.

`tests/test_api.py` runs this loop: serve 40 offers, report every credit application as declined, and run the job one day in (scale stays above 0.9: few approvals were due yet, so 40 declines carry little evidence) and again 40 days in (scale drops under 0.6). The API then stops offering that partner. On 23,051 decisions logged by the k6 runs against the 100k bundle, the job takes 4.8 s.

### Winner's curse: does pessimism pay?

The allocator picks what the model is most optimistic about, so predicted profit on chosen actions runs above the truth. A standard fix is to score with the mean of several fits minus κ standard deviations. Here the component models were refit on four 80% subsamples of training users (21 s), all five fits scored every action, and κ was chosen on period A:

| κ | Period A profit | Period A predicted | Period B profit | Period B spend vs budget | Period B declines / 1k |
|---|---|---|---|---|---|
| single model | ₹422.8 | n/a | ₹428.8 | 1.04x | 20.8 |
| 0 (mean of 5) | ₹419.1 | ₹435.5 | ₹427.1 | 1.08x | 14.8 |
| 0.5 | ₹419.1 | ₹433.5 | ₹426.6 | 1.09x | 14.1 |
| 1 | ₹413.1 | ₹427.9 | ₹424.1 | 1.09x | 13.3 |
| 2 | ₹398.0 | ₹409.8 | ₹405.4 | 1.10x | 11.7 |

Pessimism shrinks the optimism and the declines, but it does not pay: every ensemble variant earns less than the single model, and profit falls as κ grows. Serving keeps the single model. An earlier version resampled with replacement and lost ₹15 per user: duplicated rows fell on both sides of the isotonic calibration split and every bootstrap model came out overconfident.

### Off-policy evaluation

Each target policy agrees with the logged action on only 4.7% to 6.1% of the 30,000 rows, and weights reach 232, so the effective sample is 593 to 838.

| Policy | True value | IPS | Clipped IPS (50) | SNIPS | DM | DR (95% CI) |
|---|---|---|---|---|---|---|
| marginal | ₹423 | ₹504 | ₹443 | ₹503 | ₹453 | ₹510 (364 to 687) |
| Uplift | ₹376 | ₹373 | ₹348 | ₹378 | ₹403 | ₹376 (273 to 475) |
| Propensity | ₹363 | ₹362 | ₹337 | ₹370 | ₹384 | ₹375 (273 to 476) |
| Random | ₹158 | ₹116 | ₹105 | ₹115 | ₹152 | ₹109 (70 to 156) |

On this one log the weighted estimators read marginal 19% high and random 27% low, and random's DR interval just misses the truth. The direct method trusts the reward model and overstates marginal by 7%. Intervals overlap between every pair of trained policies, so this log alone could not rank them.

Overlap study: the same 20,000 contexts re-logged 30 times under logging policies with different overlap, rewards drawn from the true distributions (true value ₹426):

| Logging policy | Effective n | IPS bias / RMSE | Clipped IPS | SNIPS | DM | DR |
|---|---|---|---|---|---|---|
| Rules, sharpened (temperature 0.5) | 161 | 34 / 283 | −77 / 102 | 34 / 270 | 25 / 25 | 28 / 285 |
| Rules as logged | 537 | 17 / 93 | −38 / 74 | 18 / 90 | 25 / 25 | 15 / 88 |
| Rules + 1% uniform | 554 | −10 / 97 | −45 / 75 | −4 / 103 | 25 / 25 | −9 / 99 |
| Rules + 10% uniform | 636 | 20 / 124 | −14 / 89 | 17 / 114 | 25 / 25 | 24 / 113 |
| Fully uniform | 782 | 12 / 65 | 12 / 65 | 11 / 57 | 25 / 25 | 10 / 59 |

With the sharpened logging policy, weighted estimators err by ₹270 to ₹285; clipping trades bias for variance and cuts that to ₹102. DM has the same ₹25 error whatever the logging, because it never looks at the weights. Here that beats every weighted estimator, but only because the reward model is good; nothing in the log tells you that.

### Optimiser check

On 3,000 users: greedy ₹1,374,636 in 0.03 s; OR-Tools GLOP LP bound ₹1,374,779 in 0.06 s; SCIP integer optimum ₹1,374,774 in 0.38 s. The greedy is 0.010% under the LP bound. `tests/test_decide.py` checks greedy against both solvers on random instances at four budget levels.

### Loyalty programs

**Points.** The usual pitch compares points users with the platform average: they hold 14.8% more products. Against non-users the gap is 25.2%. Most of it is selection, since active users earn points by being active. A cross-fitted doubly robust ATT gives 9.9% (IPW 9.9%); the planted truth is 8.1%. Redemption count is left out of the adjustment set because it is caused by the program.

**Membership pricing.** Free membership alone does not show anyone would pay. The waitlist was randomised over five arms, about 4,900 users each, 90-day profit including fees minus value-back, against the no-offer control:

| Arm | Take-up | Incremental profit / offer (95% CI) | True |
|---|---|---|---|
| Free | 84.7% | −₹91 (−162 to −20) | −₹39 |
| ₹49 / month | 49.4% | −₹9 (−79 to 60) | ₹32 |
| ₹99 / month | 24.6% | ₹8 (−65 to 81) | ₹46 |
| ₹149 / month | 14.5% | ₹40 (−36 to 116) | ₹43 |

Free membership loses money, and that interval clears zero. The paid arms do not: the test picks ₹149, while the true best is ₹99. The previous simulator version drew different users for the same experiment and picked ₹99, so the pick is noise. With about 4,900 users per arm the smallest effect it can detect at 80% power is ₹100 to ₹108 per offer, and the true effects are ₹32 to ₹46. Detecting the ₹99 arm's true ₹46 against control would take about 25,000 users per arm, 5x the current sample; the ₹49 arm would take 47,000. Users that free membership moves most are not the ones who would pay: the rank correlation between estimated free-arm uplift and willingness to pay is −0.07.

## Measured vs Claimed

| Claim | Value | How measured | Date |
|---|---|---|---|
| Profit vs uplift-on-conversion, same budget | +11% (₹429 vs ₹385 per user) | period B temporal holdout, 30k users, true expected values, `python -m marginal.run all --users 100000` | 2026-12-14 |
| Profit vs propensity targeting, same budget | +15% (₹429 vs ₹374) | same run | 2026-12-14 |
| Profit vs old rules, same budget | 3.3x (₹429 vs ₹130) | same run | 2026-12-14 |
| Incentive spend to abusers | 8.3% vs 25.4% for uplift-on-conversion | same run | 2026-12-14 |
| Response history features and older rounds | ₹366.9 to ₹428.8 per user, period B | `python -m marginal.ablation`, same data and budget | 2026-12-14 |
| Gap closed toward true-type ceiling | about 40% (period B) | same ablation | 2026-12-14 |
| Greedy vs LP bound | 0.010% under | 3,000 users, OR-Tools GLOP | 2026-12-14 |
| Mid-period budget cut, fixed λ vs nightly re-solve | 1.37x vs 1.02x of budget | online replay of period B, 5 seeds | 2026-12-14 |
| Declines with approval recalibration | 20.8 to 18.6 per 1k, profit ₹427.9 to ₹429.8 | same replay, unchanged budget | 2026-12-14 |
| Membership users per arm for 80% power | 25,243 for ₹99 vs control (current 4,973) | observed variance, planted effect | 2026-12-14 |
| End-to-end pipeline, 100k users | 333 s wall, 2.7 GB peak RSS | `/usr/bin/time -l python -m marginal.run all --users 100000`, parquet ingest, Apple M4 | 2026-12-14 |
| Stage times | simulate 12 s, bronze 20 s, features 24 s, train 77 s (EconML 50 s, 4 extra fits 21 s), evaluate 195 s | same run | 2026-12-14 |
| Kafka replay, 9.08M events | 350 s (about 26k msg/s, one kafka-python producer) | `python -m marginal.run ingest --source kafka`, local single broker, 4 partitions per topic; previous simulator with two offer rounds | 2026-12-13 |
| Kafka to bronze Delta | 70 s for 9.08M rows, counts match raw exactly | Spark Structured Streaming, availableNow trigger; previous simulator | 2026-12-13 |
| Nightly control job, 23,051 logged decisions | 4.8 s wall | `/usr/bin/time -p python -m marginal.run control` on the k6 decision log | 2026-12-14 |
| /offer latency, 1 client | p50 4.4 ms, p95 4.8 ms, p99 5.3 ms, 221 req/s | `k6 run -e VUS=1 -e ITER=3000 scripts/offer.k6.js`, 1 uvicorn worker, local | 2026-12-14 |
| /offer under load, 16 clients | p50 66 ms, p95 89 ms, p99 105 to 108 ms, 238 to 239 req/s, 0 errors | `k6 run -e VUS=16 -e ITER=10000 scripts/offer.k6.js`, 1 worker, two runs | 2026-12-14 |

The 26 response-history features cost little at serving time: 1-client p50 went from 4.3 ms to 4.4 ms. Decision logging and approval repricing had added about 0.5 ms before that (p50 3.8 ms without them). Before the model calls were batched (one stacked predict per model instead of 44 small ones, identical outputs), the same 1-client test gave p50 57 ms and 17 req/s.

## Status

Works and tested: the simulator, Kafka and parquet ingest, Spark features, all models, the five-strategy benchmark, OPE and the overlap study, the program analyses, the API with metrics, the serving feedback loop, the Airflow DAGs (`airflow dags test` passes all six retrain tasks on 5k users; the control DAG is parsed and registered), the k8s manifests (`kubeconform -strict` passes on all 7 resources) and the Prometheus rules (`promtool` passes). 18 tests.

Not done or known weak:

- The Docker image and k8s manifests are validated but have not been run on a cluster; there is no Docker on the build machine.
- Prometheus counters are per process, so the image runs one uvicorn worker per pod and the HPA scales pods.
- The feedback loop has run on synthetic outcomes in tests and on k6 traffic, never on real partner callbacks. The traffic forecast assumes a steady decision rate, so a launch-day spike would make it overestimate remaining traffic until the rate settles.
- Decision logs are append-only JSONL files on a shared volume. At real volume they belong on a Kafka topic, consumed by the control job.
- Predicted profit on chosen actions still runs high. Pessimistic scoring did not fix that profitably here (see above).
- Response type is still the largest gap: knowing every user's true type would add about ₹90 to ₹100 per user over the history features.
- LightGBM does not beat logistic regression on apply prediction here.
- The pipeline image used by the CronJob is not written; the CronJob assumes it.
