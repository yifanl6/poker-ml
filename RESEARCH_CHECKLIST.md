# Poker research and application checklist

## Phase 1 · Complete the machine learning research

**Question.** How much information do public actions and opponent history add to the mathematical baseline?

| Notebook | Question or deliverable | Status |
| --- | --- | --- |
| 01–06 | Reconstruct hands, compute mathematical strength and labels, build prior histories | Complete |
| 07–09 | Establish logistic and XGBoost benchmarks for two different prediction times | Complete |
| 10–12 | Encode within-hand sequences and compare MLP, ordered GRU and shuffled GRU | Complete |
| [13a · Probability audit](notebooks/13_probability_audit.ipynb) | Evaluate probability quality, uncertainty and calibration | Complete |
| [13b · GRU optimization](notebooks/13b_gru_optimization.ipynb) | Compare controlled tuning with the original GRU on held-out families | Complete |
| [14 · Cross-hand sequences](notebooks/14_cross_hand_sequences.ipynb) | Test whether earlier completed hands add information and whether their order matters | Complete |
| [15 · Model interpretability](notebooks/15_model_interpretability.ipynb) | Explain the two current-hand GRUs using action deletion, permutation and integrated gradients | Complete |
| [16 · Probability calibration](notebooks/16_probability_calibration.ipynb) | Compare three calibration methods on unseen recording families within development | Complete |
| [17 · Final evaluation](notebooks/17_final_evaluation.ipynb) | Lock the analysis and summarize development forecasts | Development complete · Independent confirmation pending |
| [18 · Inference](notebooks/18_inference.ipynb) | Package the two GRU ensembles and verify predictions from public prefixes | Complete |

### 13a · Compare the existing models

- [x] Verify identical decisions, roles, labels and five recording-family folds within each task.
- [x] Compare log loss, Brier score and AUC using 5,000 paired resamples of 57 development families.
- [x] Check calibration, probability distributions, sensitivity to initialization and results by fold.
- [x] Compare ordered and shuffled sequences. Keep logistic M1 and the recalibrated mathematical baseline as hand-strength controls.

### 13b · Decide whether to change the GRU

- [x] Set a provisional minimum inner log loss improvement of 0.001 before switching settings. Treat this as a research choice with no direct interpretation in chips.
- [x] Test extended early stopping and a smaller recurrent state for both tasks. Also check a larger state, two dropout rates and a slower learning rate for betting.
- [x] Refit by fold and seed. Compare the original and tuned ensembles on the same development observations and report the separate exploratory zero-margin check.

Only outer fold 4 changed settings for either task. Keep the original 16-unit betting GRU as the reference for notebook 14. Carry longer early stopping forward as a hand-strength candidate. Confirm it on additional families before treating the loss gain as general.

### 14–16 · Investigate behavior and reliability

- [x] Build chronological sequences for the same opponent across earlier completed hands in the same recording. Track identity as seats rotate, allow cold starts and test for leakage.
- [x] Compare the current-hand model with ordered and shuffled histories for both targets. Isolate the role of prior wins and losses. Count hands following large losses and avoid inferring a mental state from correlations.

Ordered history did not reliably improve betting predictions and worsened hand-strength log loss. Keep the current-hand GRU for the next interpretability experiment. For humans after a large loss, the matched betting gap was +3.57 percentage points and the gap after subtracting current-hand forecasts was −0.41 points (95% interval −8.70 to +6.77).

- [x] Test removal of actions, streets and feature groups on matched observations. Compare permutation importance with integrated gradients.

Zeroing the recurrent state raised held-out log loss by 0.0691 for betting and 0.0042 for hero ahead. Actor role and mathematical strength respectively led the permutation and integrated gradients rankings. No identical action and street pattern had alternative roles within a fold, so role sensitivity cannot establish an independent effect of who acted.

- [x] Check calibration by street, position, pot size and bet size where visible. Compare untouched probabilities with Platt scaling, isotonic regression and temperature scaling fitted on inner held-out predictions.

Retain the original current-hand GRU probabilities for both tasks. No correction reliably reduced held-out log loss. Check the 1.75 percentage point underprediction of bets in pots above 10 and up to 20 BB on fresh families. This subgroup finding is exploratory.

### 17–18 · Confirm and package the forecasts

- [x] Freeze model choices, preprocessing, prediction cutoffs and metrics in [evaluation v1](config/evaluation_v1.json). Report paired development intervals and refit the six GRUs on all 57 development families.
- [ ] Confirm performance on fresh recording families. The 10 families previously examined in Notebook 07 remain excluded. Verify provenance and hand overlap before evaluating a new cohort.

The development GRU reduced log loss relative to XGBoost by 0.01600 for opponent betting (95% interval 0.01332 to 0.01863) and 0.00227 for hero ahead (−0.00214 to 0.00671). The hero comparison remains uncertain. These results use out-of-fold predictions.

- [x] Save weights, feature order, scaling, event vocabulary, identity calibration and versions in the [inference bundle](artifacts/gru_v1.zip). Verify both the six full-development refits and the 30 held-out fold models. Rebuild all 20,753 decision inputs from their PHH prefixes.

Use [Predictor](src/inference.py) with hero cards and public actions. The packaged refits are for inference. Keep using out-of-fold predictions for development comparisons.

## Phase 2 · Decision intelligence

**Question.** Which legal action has the highest expected value under stated assumptions about the opponents and future play?

| Notebook | Purpose | Status |
| --- | --- | --- |
| [19_multiway_decisions](notebooks/19_multiway_decisions.ipynb) | Expand beyond heads-up opening bets to every pre-action state and live opponent. | Complete |
| [20_opponent_ranges](notebooks/20_opponent_ranges.ipynb) | Predict distributions over legal hidden holdings using visible cards, blockers and public actions. Measure probability assigned to actual holdings. | Complete |
| [21_equity_simulation](notebooks/21_equity_simulation.ipynb) | Simulate compatible holdings and remaining board cards. Verify split-pot shares and compare range assumptions. | Complete |
| [22_action_response](notebooks/22_action_response.ipynb) | Predict fold, check, call, bet or raise for the next actor using the legal action set and public history. | Complete |
| [23_bet_sizing](notebooks/23_bet_sizing.ipynb) | Model responses to different legal sizes and flag sizes with little historical support. | Complete |
| [24_expected_value](notebooks/24_expected_value.ipynb) | Compare legal actions and optimize sizing under explicit assumptions about future play and chip costs. | Complete |
| [25_strategy_evaluation](notebooks/25_strategy_evaluation.ipynb) | Evaluate decisions, simulation assumptions, profitability and regret against known policies. Account for unobserved alternatives in historical play. | Complete |

Notebook 19 preserves the 57 development families and five folds. The 2,777 multiway postflop decisions come from 465 distinct hands. Only 59 face a raise, including no observed calls. Keep rare situations visible when evaluating response and sizing models.

Notebook 20 estimates a [range per opponent](src/ranges.py). Adding postflop actions reduced multiway log loss by 0.04834 compared with preflop actions alone (paired 95% interval 0.03442 to 0.06090). The 90% sets covered 95.15% of recorded holdings. Use the matching fold model for development evaluation and the [full model](artifacts/ranges_v1.json.gz) for new hands.

Notebook 21 [simulated showdown shares](src/equity.py) for 24,328 postflop decisions. Across 2,777 multiway decisions, action-based ranges reduced mean squared error by 0.01039 relative to uniform dealing (paired 95% interval 0.00844 to 0.01252). The reference integrates every legal runout given the recorded live hands. Narrowing the ranges gave no clear improvement. Keep the original ranges and use the saved development forecasts in `data/processed/equity/oof.csv.gz`. Reserve `reference.csv.gz` for evaluation.

Notebook 22 verified [public response probabilities](src/response.py) for all 74,575 development decisions. Log loss fell from 0.65974 to 0.62231 against smoothed frequencies. The multiway postflop gain came from unopened pots. Across 663 multiway decisions facing a wager, the gain was −0.01268 (paired 95% interval −0.03017 to 0.00461). For the 59 responses to a raise, the model predicted 20.6% calls on average and none were observed. Keep the Phase 1 GRU for heads-up check-or-bet decisions when the observer's cards are available.

Use the [public model](artifacts/response_v1.json.gz) for new prefixes and matching fold models for branches in development recordings. The later decision simulations assume equal starting stacks with no side pots.

Notebook 23 found an average log loss reduction of 0.00980 (95% interval 0.00683 to 0.01267) from including price, with no clear gain over Notebook 22. Use [sizing neighborhoods](src/sizing.py) for historical support. No multiway postflop raise response met the exploratory threshold of 30 hands and 10 families within 0.10 pot fractions.

Notebook 24 compares legal postflop actions using [a bounded betting tree](src/expected_value.py). On river 100_11 the top covered choice switches from checking to a quarter-pot bet when hero always calls a raise. On flop 100_3 the call estimate changed sign across seeds and all raises failed the support screen. These decision values depend on the assumed continuation and are not realized profits.

Notebook 25 evaluated 1,313 checked-to heads-up rivers against [three simulated defenders](src/strategy.py). The screened strategy ranged from −1.00 to +2.60 BB per decision relative to checking. Only one of 408 unrestricted all-ins met the historical support screen. Replacing those all-ins with checks changed the sign of the gain against two defenders. Keep the assumptions and support flags visible in any replay. These simulations do not establish real-world profitability.

## Phase 3 · Interactive replay application

- [x] Load all six CPU GRUs and the full-development range, response and sizing models once per worker.
- [x] Rebuild position, cards, stacks, pot, commitments and pending actions from a public PHH prefix and hero cards.
- [x] Connect the [FastAPI service](src/api.py) to the model bundles and legal decision engine. See the [API guide](API.md) for requests and [integration tests](tests/test_api.py) for reference predictions.

- [x] Connect the [React replayer](web/src/App.jsx) to public states, range estimates, current lead, showdown equity and action values. Opponent cards stay hidden.
- [x] Save and restore replay branches and cursor positions in a local [PostgreSQL library](src/library.py).
- [x] Show held-out metrics, interactive calibration plots and simulated strategy comparisons on the [research dashboard](web/src/Research.jsx).
- [x] Explain recommendations and their uncertainty. Validate chip conservation, legal moves, deterministic replay and agreement with saved inference artifacts.
- [ ] Monitor changing input distributions and probability reliability on new recordings.

## Phase 4 · Docker

- [x] Separate the [simulation worker](src/worker.py) from the public API and test parity, timeouts and recovery.
- [x] Define a [CPU image](Dockerfile), [Compose stack](compose.yaml) and [automated service checks](.github/workflows/services.yml).
- [x] Build the image and run the [Docker lab](ops/README.md) with a real engine. Compare one and two workers.

## Phase 5 · Kubernetes

- [x] Define [services, deployments, storage and CPU autoscaling](ops/k8s). Validate the resource schemas.
- [x] Prepare [Minikube deployment and recovery exercises](ops/cluster.sh) and a [loopback load test](ops/probe.py).
- [x] Start the local cluster and verify service discovery and persistence.
- [x] Replace a worker pod, observe recovery and measure scale-out to three workers and scale-down to one.

## Phase 6 · Production engineering

- [x] Build a [CI/CD workflow](.github/workflows/services.yml) with separate tests, manual cluster validation and opt-in private deployment.
- [x] Register and independently reload the local [MLflow model](ops/registry.py) and compare its results with both deployments.
- [x] Monitor the Compose API and worker with [Prometheus](ops/monitoring), structured request logs and alert rules.
- [x] Measure [local benchmark results](ops/benchmark.md) and retain reproducible commands.
- [x] Render [private cloud manifests](ops/k8s/kustomization.yaml) and validate against the local Kubernetes API.
- [ ] Run the workflow on GitHub and verify deployment in an authorized cloud environment. See the [production guide](ops/production.md).
