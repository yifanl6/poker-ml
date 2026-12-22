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
| 15 · Interpretability | Investigate what actions and variables influence the selected models | Planned |
| 16 · Probability calibration | Assess and, if useful, correct probability errors within training folds | Planned |
| 17 · Final evaluation | Lock the analysis and confirm performance on fresh recording families | Planned |
| 18 · Inference | Save models and processors and verify new predictions after reloading | Planned |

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

- [ ] Test removal of actions, streets and feature groups on matched observations. Compare permutation importance with integrated gradients.
- [ ] Check calibration by street, position, pot size and bet size where visible. Compare untouched probabilities with Platt scaling, isotonic regression and temperature scaling fitted on inner held-out predictions.

### 17–18 · Confirm and package the forecasts

- [ ] Freeze model choices, preprocessing, estimands and metrics. Notebook 07 previously examined the original reserved recordings. Use fresh recording families for independent confirmation and report paired intervals.
- [ ] Save weights, feature order, scaling, event vocabulary, calibration maps and versions. Verify that reloaded predictions reproduce held-out examples at the correct information cutoff.

## Phase 2 · Decision intelligence

**Question.** Which legal action has the highest expected value under stated assumptions about the opponents and future play?

- [ ] **19 · Opponent ranges.** Estimate probabilities over legal two-card holdings using public actions, hero cards and board blockers. Evaluate the probability assigned to actual holdings.
- [ ] **20 · Multiway inference.** Combine compatible holdings without duplicating cards. Estimate which player leads and allow ties.
- [ ] **21 · Showdown equity.** Enumerate or simulate legal remaining cards. Check tie-adjusted pot shares against exact small examples, including split and side pots.
- [ ] **22 · Opponent responses.** Model legal responses conditional on action, wager size, position, stacks and history. The opening-bet model alone cannot estimate responses to a hypothetical raise.
- [ ] **23 · Expected value.** Estimate net returns in big blinds for legal actions under explicit future strategies, including future costs, fold probability and uncertainty.
- [ ] **24 · Bet sizing.** Compare legal raise sizes, report uncertainty and flag actions with too few comparable examples.
- [ ] **25 · Strategy evaluation.** Measure profitability and decision regret against known policies in simulation. Historical records reveal only the outcome of the action taken. State assumptions for any off-policy estimates.

## Phase 3 · Interactive replay application

- [ ] Show public information, estimated ranges, current lead probability, showdown equity and action values separately. Reveal hidden cards only in review mode.
- [ ] Explain recommendations and their uncertainty. Validate chip conservation, legal moves, deterministic replay and agreement with saved inference artifacts.
- [ ] Monitor changing input distributions and probability reliability on new recordings.
