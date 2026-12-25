# Six-seat opponent ranges

Play reviews use a model trained on practice bots. The [simulation API](API.md#practice-decision-simulations) also offers uniform probabilities and a model trained on professional play. The existing Replay benchmark still uses V1.

## How a range changes

Each live opponent starts with equal weights over all two-card combinations. For each earlier action by that opponent, the model estimates how likely the action was for each candidate pair in that public situation. The engine multiplies the weights by those likelihoods, removes cards visible to the hero and normalizes. A player yet to act stays uniform. The simulation draws compatible sets of hands across seats.

Five regularized logistic regressions cover an unraised preflop pot, the big blind's option, a preflop raise, an unopened postflop round and a postflop wager. Features include position relative to the button, price to call, pot and commitments in big blinds, remaining players, initiative, starting hand class, current hand rank percentile and straight and flush draws. A subset of card features interacts with the public context. The professional model groups opening bets into up to half pot, above half through full pot and above pot. Bots sample a size after choosing to bet, so the bot model pools opening bet sizes.

Only the board and action history available at each decision enter that update. The hero's move under review, later cards and showdown reveals are excluded. Cards in folded hands remain unknown. The model estimates each seat separately and does not learn individual player identities or a joint strategy. The call rate for a hypothetical new wager remains a user assumption.

## Professional play

The comparison uses the original five recording-family folds on 57 development families, 8,146 hands and 74,575 decisions. The ten reserved families were excluded. At each decision, scores are averaged across eligible opponents before averaging over decisions. Positive loss reductions favor V2. Intervals use 5,000 paired bootstrap resamples of recording families with fixed out-of-fold predictions. These are internal development results.

| Measure | V1 | V2 |
| --- | ---: | ---: |
| Exact holding log loss | 6.51739 | 6.47428 |
| Exact holding log loss after the opponent acted | 5.97385 | 5.90352 |
| Multiclass Brier score | 0.997704 | 0.997555 |
| Multiway postflop 50% coverage | 59.63% | 51.08% |
| Multiway postflop 90% coverage | 95.15% | 91.52% |
| Heads-up postflop 50% coverage | 49.39% | 49.56% |
| Heads-up postflop 90% coverage | 90.34% | 91.09% |

Exact holding log loss measures the negative natural logarithm of the probability assigned to the actual pair. V2 reduced this loss in all five folds. The pooled reduction was **0.04311** with a 95% interval of **[0.03925, 0.04701]**. Coverage measures how often the actual pair falls in the highest-probability set containing the specified mass, with fractional credit for boundary ties. Closer to nominal is better. Heads-up 90% coverage moved further from its target.

On 21,551 heads-up postflop decisions, summing range mass over hands strictly behind the hero reduced binary log loss from 0.48125 to 0.47938. The 95% interval for the reduction was **[−0.00017, 0.00395]**. The Brier reduction was 0.00072 with interval [−0.00003, 0.00151]. Both include zero. Better estimates of exact holdings have yet to establish a reliable improvement in predicting the current leader.

A separate check reconstructed 500 decision prefixes in Play. For the 783 recorded opponent holdings, probability differences from the offline forecasts were below 1e−12.

## Practice bots

The shipped Play v2 range model and scores below describe the original practice policy. Live bots now use a visible-card heuristic, prior results and public Hero tendencies. They receive no equity estimates. The analysis panel still uses the earlier model to approximate opponent holdings. These scores have yet to be revalidated for the adaptive bots.

The Play v2 model trained on 4,000 simulated hands. A separate random seed produced 1,000 evaluation hands with 2,552 hero decisions and 6,854 opponent observations. The hero seat rotated and also used a practice bot policy. Half the hands used 100 BB stacks and the rest sampled each stack from 20 to 200 BB.

Every seat independently draws one of six styles with equal probability. Each decision includes six style indicators in addition to the public features. Every third hand masks all styles during both training and evaluation, so the model learns an unknown-style case for Hidden tables. The bot log loss was 6.84483 on visible lineups and 6.90270 on hidden lineups. These subsets contain different hands.

During that study, each bot evaluated 64 random runouts and varied its willingness to call, aggression and bet sizes by style. In unraised preflop pots, the entry threshold was capped at eight percentage points above an equal share of the pot. Against a raise or a postflop bet with multiple opponents, the bot counted 40% of possible pending calls toward the pot for its fold decision only.

| Range assumption | Exact holding log loss | Reduction with bot model, 95% interval |
| --- | ---: | ---: |
| Uniform | 7.02725 | 0.16128 [0.13334, 0.19027] |
| Professional V2 | 8.54391 | 1.67794 [1.49855, 1.85852] |
| Play bots | 6.86596 | Reference |

The paired bootstrap resampled whole simulated hands 5,000 times. These results apply to the earlier bot policy in self-play. Human betting patterns, preset or custom lineups and custom stacks can produce different situations.

## Reproduce

To reproduce the original practice study, use the bot policy at commit `820304a`. Running the bot study on the current checkout uses the revised policy. Use the existing development-only multiway tables, V1 fold models and V1 out-of-fold scores. Run from the repository root.

```sh
.venv/bin/python -m src.range_v2_cv
.venv/bin/python -m src.range_v2_audit
.venv/bin/python -m src.range_play_study
.venv/bin/python -m unittest tests.test_range_v2 tests.test_simulation
```

Generated weights and CSV reports go to `data/processed/ranges_v2/`. The bot study compares against the shipped `artifacts/ranges_v2.json.gz`. Verify the regenerated professional weights match that file when reproducing the comparison. The app loads both that file and `artifacts/ranges_play_v2.json.gz`. Training does not overwrite serving artifacts.
