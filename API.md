# Poker replay API

Use this local FastAPI service to replay a six-seat hand, forecast the next action and compare hero's legal postflop choices. Replay and inference use the 50/100 blinds and 10,000-chip starting stacks from the Pluribus recordings.

## Start the server

For the full application with persistent saved hands, see the [local launcher](README.md). To run the standalone API from the project root with a Python 3.11 virtual environment, run

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open the [interactive API documentation](http://127.0.0.1:8000/docs) to try the example requests. Use [the health check](http://127.0.0.1:8000/health) to confirm readiness. Each worker loads the CPU models from `artifacts/` once at startup. No CSVs, notebooks, raw hands or retraining are required at runtime. Keep the unauthenticated development server on localhost.

| Request | Output |
| --- | --- |
| `GET /health` | Model counts, device, saved-hand availability, simulation mode and bundle fingerprint |
| `GET /metrics` | Prometheus counters, latency histograms, in-flight requests and model fingerprint |
| `GET /v1/research` | Development metrics, calibration bins, confidence intervals, synthetic strategies and the research guide with aggregate scores and learning curves |
| `GET /v1/hands` | Local saved replays, newest first |
| `POST /v1/hands` | Save a title, validated hand, cursor and optional source label |
| `DELETE /v1/hands/{id}` | Remove a saved copy by UUID |
| `POST /v1/state` | Table, positions, stacks, pot, turn order and legal actions |
| `POST /v1/predict` | Table plus public next-action forecasts and an applicable hero-aware GRU forecast |
| `POST /v1/analyze` | Predictions, range summaries, current lead, showdown share and action values when hero is next postflop |
| `POST /v1/play` | Start a practice table with one human and five bots |
| `GET /v1/play/{game_id}` | Resume the current public state and your cards |
| `GET /v1/play/{game_id}/insights?revision=0` | Live equity, action values and next bot responses for the current human turn |
| `POST /v1/play/{game_id}/step` | Move, advance, pause, resume, end or start the next hand |
| `POST /v1/play/{game_id}/simulate` | Compare actions at an ended practice decision |
| `POST /v1/reviews/{review_id}/simulate` | Run the same calculation on a PostgreSQL review |
| `POST /v1/play/{game_id}/save` | Save the ended session in PostgreSQL and return its review ID |
| `GET /v1/reviews` | List saved practice reviews, newest first |
| `GET /v1/reviews/{review_id}` | Read the complete saved recording |
| `DELETE /v1/reviews/{review_id}` | Remove a saved session by UUID |

### Practice tables

Send `{}` for the default buy-in, random cards and random seat. For a custom first deal use a body like this.

```json
{"name":"Yifan","chips":500,"small":3,"big":7,"seat":"p3","cards":"AsAd","bot_stacks":[300,400,500,600,700]}
```

The optional five bot stacks follow seat order, skipping the human. Each defaults to `chips`. Use positive whole chips up to one billion per starting stack or blind with the small blind below the big blind. Seats stay fixed while positions rotate.

Set `table_mode` to `mixed` (default), `hidden`, `beginner`, `aggressive` or `custom`. Mixed and Hidden sample each bot independently and uniformly from all six styles with replacement. Beginner samples from tight-passive and calling station. Aggressive samples from both aggressive styles and maniac. Styles persist for the entire table.

Custom requires five `bot_personalities` in the same order as `bot_stacks`. Valid values are `tight_aggressive`, `loose_aggressive`, `tight_passive`, `calling_station`, `maniac` and `balanced`. For other modes omit this field or send null.

```json
{"table_mode":"custom","seat":"p3","bot_personalities":["maniac","balanced","calling_station","tight_aggressive","loose_aggressive"]}
```

Table responses and saved reviews include `table_mode` and a seat-to-style map in `bot_personalities`. Hidden omits the map entirely. On Hidden tables, the range model uses its unknown-style estimate. Betting simulations sample styles independently by seat, uniformly at first and then weighted by earlier public VPIP and PFR. Reviews predating table modes use Balanced as a proxy.

Live tables and new recorded hands include `profiles` keyed by seat. Each snapshot contains `hands`, `vpip`, `pfr`, `aggression`, `fold_rate`, `faced`, `last_bb`, `net_bb` and `momentum` from completed hands before the deal. Undefined rates and the first previous result are null. Each result updates momentum to half its previous value plus half the latest result in BB divided by 10 and clipped to [−1, 1]. Reviews reconstruct missing snapshots from earlier hands. Rebuys do not count as profit.

Use the returned `id` and latest `revision` for each step. For example, `{"revision":0,"action":"raise","to":21}` raises to 21 total on the current street. Only `bet` and `raise` accept `to`. Choose from `state.legal_actions` when `state.actor` is the human. Use `advance` for one bot action or the next board, and `next` after settlement. A stale revision returns 409. Fetch the latest state before proceeding.

Each step increments the revision. Send `{"action":"pause","revision":1}` to freeze an active game at revision 1. A paused game accepts only `resume` or `end`. Ending an active or paused game is final. The response and subsequent table reads include a `review` with seat names and ordered hands. Each hand has a public event list and table frames. Frame zero includes both blinds, then frame *i* includes the first *i* subsequent actions or deals. Only a settled frame has a result. An unfinished hand stays at its last observed frame.

Saving an ended game uses the server recording and is idempotent. Repeated saves return the same UUID, which is separate from the live table ID. Only saving and the reviews library require PostgreSQL for this workflow.

Treat the table ID as private. Use a single API process. It retains the 128 most recently accessed tables in memory. Restarts and eviction expire them with a 404. Opponents' cards are visible only for live seats at a contested showdown.

### Live Play insights

The default response is one JSON report. Append `&progressive=true` to `/v1/play/{game_id}/insights?revision={revision}` for newline-delimited JSON. The first line contains `revision`, `equity`, `current_ahead`, `deals`, `exact` and `pot_ratio`. The final line repeats these fields and adds `paths` and `values`. A cache hit can return only the final line. Parse complete lines across transport chunks. If the revision changes after streaming begins, the stream may end early. Ignore stale results and use the current revision.

Use the revision from the current table. The server returns 409 for stale revisions, paused or ended tables and turns where the human cannot act. This read-only request uses the recorded public prefix, the human's cards and the betting rules. It has no access to private bot cards or the deck. The response echoes the revision. Discard the result after a move.

The server samples 2,048 compatible deals from the Play bot model or enumerates small spaces exactly. `equity` splits ties. `current_ahead` excludes ties and is null preflop. `pot_ratio` gives eligible chips already in the pot per chip to call, or null for a free check.

Each row in `values` includes `action`, a street total `to` for wagers, and estimated net `ev_bb`. Quick wagers add 50% or 75% of the pot after calling, rounded to whole chips and clipped to legal limits. For each wager, `reply` gives the next responding seat and probabilities in `fold`, `call` and `raise_to`. The server runs 384 paired betting simulations per action. The `exact` flag covers equity only. Simulated bots and live bots use their own cards and public information. Neither receives equity estimates.

### Practice decision simulations

Choose the frame immediately before a recorded human action. The hand number starts at 1 and the cursor starts at 0 after both blinds. For example, if you started in seat 3, you can analyze the first preflop decision with this request after ending the game.

```json
{"hand_number":1,"cursor":0,"range_mode":"bots","response_mode":"adaptive","trials":4096,"seed":42}
```

Both simulation routes accept the same fields. Active and paused sessions return 409. Missing records return 404. Bot actions, unplayed decisions, invalid sizes and incompatible ranges return 422. The engine uses the public frame, your own cards and your selected action. It never conditions on subsequent events, revealed opponent hands or the actual runout.

- `range_mode` defaults to `"uniform"` for API clients. The Play review panel requests `"bots"` for the model trained on simulated Play hands. Use `"trained"` to explore how the same actions would look under the professional V2 model. Both models start uniform and use each live opponent's earlier actions. See [range validation](RANGE_MODEL.md).
- `ranges` optionally assigns positive relative weights to unordered holdings for live opponents, such as `{"p2":{"AsKd":3,"QdQh":1}}`. Manual entries override the chosen model seat by seat. Known cards and collisions are excluded, then compatible deals are renormalized.
- `wager_totals` adds up to eight legal total street commitments. The default set includes passive actions, the minimum, half pot, pot, all-in and your exact move, respecting raise limits. Pot fractions apply after matching the current price.
- In `response_mode: "adaptive"` (default), play continues under the table rules, including reraises, short all-ins and later betting. Hero follows a balanced policy after the tested move. The response includes the prior `profiles` and `paths` (up to 768 per action). Each value includes `reply` for wagers, `raise_rate` for any opponent raise on this street and `later_bet_rate` for any later opponent wager before Hero exits. These rates use all simulated paths as the denominator.
- In `response_mode: "fixed"`, `call_probability` defaults to 1. Opponents independently call a new wager at that rate or fold. After passive moves, everyone matches outstanding bets up to their stack. No later bets or raises occur. The engine averages over caller combinations and returns `paths: 0`. Supplying only `call_probability` selects fixed mode for older clients.
- `trials` ranges from 256 to 20,000 and defaults to 4,096. The seed defaults to 42. For equity, the engine enumerates small spaces with up to 50,000 combinations before collision filtering. Larger spaces use Monte Carlo deals. Adaptive betting always uses simulation, sharing holdings, runouts and a random seed across candidate moves.

The response echoes `range_mode`. Each seat in `opponent_ranges` reports its `source` (`uniform`, `manual`, `ranges_play_v2` or `ranges_v2`), the number of supported `combinations` and up to five `top_classes` with probability mass summed across suits. Uniform seats have an empty class summary. These probabilities precede collision filtering between opponents. `weighted_seats` lists seats using manual or learned probabilities.

The response gives `win`, `tie`, `loss` and tie-adjusted `equity` against all live opponents at showdown. `current_ahead` counts strict leads on the visible board and is null preflop. `pot_odds` is the call cost divided by the eligible pot immediately after calling, before further contributions. It is null when checking is free.

Each row of `values` reports the new chips committed, expected net chip change from this decision, EV in big blinds and the difference from the highest tested EV. Folding has zero incremental value. Side pots use the same eligibility and odd-chip order as Play. `best_index` is the zero-based index of the highest estimated value under these assumptions. `played` identifies the actual decision. `gap_mc_se_chips` is the paired sampling standard error for the difference using the same deals. Sampling errors omit uncertainty from selecting a maximum and from assumptions about ranges and behavior.

For a synthetic decision in Python, pass a public Play frame directly.

```python
from src.play import Hand
from src.simulation import Settings, simulate_decision

hand = Hand([500, 300, 450, 800, 120, 500], 3, 7, hero=2, cards="AhKs")
report = simulate_decision(hand.view(), Settings(call_probability=0.5, wager_totals=[21]))
print(report["equity"], report["values"])
```

### Separate simulation worker

The [infrastructure lab](ops/README.md) sets `SIMULATION_URL=http://worker:8000` on the API. Only `POST /v1/analyze` crosses that boundary. Practice decision simulations run in the API thread pool. With this variable unset the API performs analysis in process. The private worker uses `src.worker:app` and exposes analysis, health and metrics. It has no database credentials. Each replica handles one CPU job at a time.

The API reports `simulation` as `worker` or `local`. Its health endpoint checks the API process itself, so a worker outage leaves replay and prediction available. Use the lab's smoke check to verify the whole path. Analysis returns 503 for an unavailable worker, 504 for a timeout and 502 for an invalid or failed upstream response. Invalid public actions still return 422. Setting `REQUIRE_DATABASE=1` makes API startup fail if PostgreSQL cannot initialize so the container manager can retry.

## Replay a decision

Each request is independent. Send hero's two cards and just the public events that have already happened. Shorten the list to rewind. Append one event to advance or try an alternative. Start with an empty list to see the blinds. Omit the action being predicted.

```sh
curl -sS http://127.0.0.1:8000/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "hero":"p4",
    "cards":"Ah4h",
    "actions":[
      "p3 f","p4 cbr 210","p5 f","p6 f","p1 cc","p2 f",
      "d db 7d5h9d","p1 cc","p4 cc","d db 7c","p1 cc","p4 cc","d db Qh"
    ]
  }'
```

The example ends on the river with 520 in the pot and p1 to act. The GRU gives a 37.77% probability of an opening bet. Append `"p1 cbr 230"` to the list to reach p4's decision with 750 in the pot. The GRU target changes to the chance of hero currently leading, approximately 19.34%. These values check reproduction of the trained models on an example hand.

### Public PHH events

| Form | Meaning |
| --- | --- |
| `p3 f` | Fold when facing a wager |
| `p1 cc` | Check if free, otherwise call |
| `p4 cbr 600` | Bet or raise to a **total street commitment** of 600 chips |
| `d db 7d5h9d` | Flop |
| `d db 7c` | One turn or river card |

Seats p1 through p6 correspond to SB, BB, UTG, HJ, CO and BTN. Use ranks 2–9, T, J, Q, K, A and suits c, d, h, s. Public prefixes exclude private deals, showdown reveals and settlement events. Invalid cards, private events, extra fields, out-of-turn moves and illegal wagers return HTTP 422. Send canonical PHH strings with single spaces.

The state reports chips before any final pot award. Only `betting` has a next actor. At `awaiting_board`, append the next street. The other terminal states are `showdown` and `uncontested`. A player's hand commitment includes the blinds. Street commitments reset when the board advances. The last wager retains its original street. Raise fractions use the additional increase divided by the pot after matching.

## Interpret forecasts

- `public_action` estimates the acting seat's five move probabilities using only public information. Illegal actions have probability zero. When the actor is hero, this describes likely behavior. The context counts summarize broad training situations.
- `"target":"target_bet"` in the `gru` object predicts the opponent's opening bet after accounting for hero's cards. The public model and GRU use different information.
- `"target":"target_ahead"` estimates a strict current lead for hero immediately facing an opening bet. Both tasks require two active postflop players including hero. Read `gru_unavailable` when `gru` is null.
- At a closed round the state remains available and `public_action` is null.

## Analyze a three-way flop

```sh
curl -sS http://127.0.0.1:8000/v1/analyze \
  -H 'Content-Type: application/json' \
  -d '{
    "hero":"p2","cards":"2hKc",
    "actions":["p3 f","p4 cbr 225","p5 f","p6 f","p1 cc","p2 cc","d db 3d6h9d","p1 cbr 170"],
    "seed":42,"trials":2048,"reply":"fold"
  }'
```

Only this endpoint takes simulation options. Defaults appear in the example. Use 256 to 8,192 trials and an unsigned 32-bit seed. Heads-up river calculations enumerate all 990 possible holdings. Other cases use compatible simulated deals and the same draws across legal actions.

- `equity.current_ahead` measures a strict lead against all live opponents on the visible board under the estimated ranges. `showdown_share` counts split pots and future board cards assuming all players continue. Its Monte Carlo standard error measures sampling noise only.
- `top_range_classes` gives the five highest-probability starting hand classes for each rival before resolving collisions between opponents. The displayed masses are unnormalized excerpts of each full distribution.
- `values` measures net BB from this decision. A fold now costs zero. The tree allows one additional opposing bet or raise at half the pot after matching, subject to legal bounds. Set `reply` to `fold` or `call` for hero's response. Subsequent streets run out without betting. There is no rake or side-pot model.
- `best_eligible_move` maximizes estimated value across passive moves and historically supported aggressive sizes. Support counts are for the immediate response. Values depend on model assumptions and can change with the seed, especially for close decisions. See [Notebook 25](notebooks/25_strategy_evaluation.ipynb) for the sensitivity of simulated gains to all-ins and defender behavior.

Run `.venv/bin/python -m unittest tests.test_api tests.test_inference` for HTTP and GRU integration checks. Only the original inference tests use a local development PHH example. The API tests run without reading training tables.

## Sandbox

`POST /v1/sandbox` evaluates a standalone Hold’em showdown without reading or changing any practice table, replay or saved hand.

```json
{
  "hero": ["Ah", "8h"],
  "board": ["Kh", "Th", "6c", "2d"],
  "opponents": [["Ks","Kd"], null],
  "pot": 400,
  "seats": [
    {"stack": 100, "bet": 0},
    {"stack": 1000, "bet": 200},
    {"stack": 500, "bet": 50, "folded": true}
  ]
}
```

Supply two hero cards and one to five opponents. Each opponent is either a specific pair or `null` for a uniformly random hand. The board defaults to empty and accepts 0, 3, 4 or 5 cards. Repeated or invalid cards return HTTP 422.

The response gives `method`, `deals` and `players` in hero-first input order. Each player has outright `win`, shared best hand `tie`, `loss` and fractional pot `equity`, all on a 0–1 scale. Exact enumeration covers fixed hands from the flop onward and one unknown opponent from the turn onward. Other cases sample 10,000 deals without replacement within each deal, using a local seed of 42.

Optional `pot` is the shared pot from earlier streets. Optional `seats` lists the hero first and one row per opponent. Each stack includes the current street bet. Amounts are whole chips from 0 to 1,000,000,000. Bets cannot exceed stacks and at least one player must remain live. Folded players leave their bets and block known cards. Remaining players call the highest live bet up to their own stacks. No further raises or rake are modeled.

`betting.current` is the pot before any projected calls. `calls` and `refunds` list additional commitments and unmatched returns by seat. `final` excludes refunds. Each pot records its amount and zero-based eligible seats. Each player's `equity` refers to the main showdown, `payout` is their expected chips across pots excluding refunds, `eligible` totals the pots they can win and `pot_share` is their share of the combined final pot. With a zero final pot the share falls back to showdown equity.

## Saved hands

Use the local launcher or supply a PostgreSQL `DATABASE_URL`. Otherwise library endpoints return 503 and analysis remains available. A saved entry contains `title`, `hand` with the same shape as a state request, an integer `cursor` from zero through the action count and an optional `source` label for the example. The server returns an ID and creation time. The cursor is the number of completed public events. The frontend sends only the prefix ending there for inference. No actual opponent holdings are accepted or stored.
