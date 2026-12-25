# RiverLens · Poker ML

RiverLens is a local Texas Hold’em practice and research app. Play against five bots, test a hand in Sandbox, or replay four recorded hands from the 2019 Pluribus study. The research dashboard walks through the models trained on the study data. The React interface and FastAPI server use the packaged models in `artifacts/` and run without the raw research dataset.

For Phases 4 and 5, follow the [Docker and Kubernetes lab](ops/README.md) to run a separate simulation worker, test failures and measure autoscaling. The [Phase 6 guide](ops/production.md) covers this Mac's local setup, MLflow, Prometheus, benchmarks and the private cloud release workflow. The native setup below works independently.

## Run the application

For the fastest Play analysis, Docker builds the native simulation loop automatically. For a local Python install, follow the [optional compiler steps and Phase 7 benchmarks](ops/play_performance.md). Live equity and pot odds appear first, followed by action values and opponent responses. You can act while those calculations run.

Use Python 3.11, Node.js 22.12 or newer and npm. From the project root on macOS or Linux, run

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
npm ci --prefix web
npm run build --prefix web
.venv/bin/python -m src.serve
```

| Open locally | What you can do |
| --- | --- |
| [Play](http://127.0.0.1:8000/#play) | Choose a table, play a session and review your decisions. |
| [Sandbox](http://127.0.0.1:8000/#sandbox) | Set cards and bet sizes, then compare the price of a call with your equity. |
| [Replay](http://127.0.0.1:8000/#replay) | Step through a recorded hand or try a different betting line. |
| [Saved hands](http://127.0.0.1:8000/#saved) | Return to saved replays and practice reviews. |
| [Research](http://127.0.0.1:8000/#research) | Explore model comparisons and calibration. |
| [API documentation](http://127.0.0.1:8000/docs) | Inspect request formats and try the endpoints. |

Stop with Ctrl+C. To restart after setup, run only the last command. After pulling frontend changes, rebuild with `npm run build --prefix web`. Restart the server to load Python changes. Save any practice reviews you want to keep before restarting.

The local launcher starts PostgreSQL on a private socket, stores its cluster under `.riverlens/postgres/` and stops it on exit. If a local pgserver wheel is unavailable, install `requirements.txt` instead and set `DATABASE_URL` to a dedicated PostgreSQL database where the application can create the `riverlens_hands` and `riverlens_reviews` tables. The API guide also covers running without a database. This single-user app has no login. Keep it on localhost.

## Look up poker terms

Hover over a dotted term such as **HJ**, **BB** or **Showdown equity**, or focus it with Tab, to see a short definition. Click, tap or press Enter for the full explanation and examples. Escape dismisses the preview or dialog. Use **Glossary** in the header to search by abbreviation or full name. Opening the full glossary pauses automatic bot moves and playback. Hovering lets play continue.

## Compare hands in Sandbox

Click a player or their cards to edit a hand. **Keep random** leaves an opponent face down and samples the remaining deck across simulations. **Deal a random pair** reveals one possible holding and keeps it fixed. You can also select two specific cards. **Randomize all opponents** returns every opponent to a random hand while keeping chips and bets unchanged.

Select a street to add or change cards, or remove the most recent street to step back. **Use replay** copies your cards, the visible board and the active opponent count at Replay’s current step. It clears folds, leaves opposing hands unknown and keeps the hypothetical chips and bets for seats that remain.

### Set up the players

Use **Add opponent** or **Remove opponent** above the table to play with two to six seats. Choose which opponent to remove, or use the × on their seat. Removing a player frees their cards and clears their bet. Folding keeps both in the scenario.

Select **Dealer** above the table to mark every position clockwise. The button is labeled **D**. With two players, the dealer posts the small blind. With three or more, the two seats after the button post the small and big blinds. The remaining positions are CO, HJ and UTG as seats are added. Folding leaves the positions unchanged. Removing the dealer moves the button to the next player clockwise.

**Small blind** and **Big blind** default to 50 and 100 chips. Selecting a dealer, changing the blinds or resizing the table sets both blind bets, capped at each player's stack. You can edit those bets afterward. These controls set the current round's contributions even if you have already added community cards. Leave the dealer unselected for manual setup. Clearing the dealer removes automatically posted bets and keeps manual edits.

Showdown equity stays above the independently scrolling player list. Each player badge shows chips left and the amount already in this round. Enter the pot from earlier streets under the table. In **Stacks and bets**, set each player's **Total chips** at the start of this betting round and the amount already committed under **Bet**. For example, 500 total chips with 150 bet leaves 350 behind. Check **Fold** to exclude a player from winning. Their bet stays in the pot and any known cards still block future deals. Uncheck the box to bring them back.

The table shows the pot now. The projected pot assumes every active player matches the highest live wager up to their own stack. Sandbox separates side pots, returns unmatched chips and excludes side pots you cannot win from your call price. It treats the earlier pot as shared by all remaining players and assumes no further raises or rake.

### Try changing just the bet

The example starts with A♥ 8♥ against K♠ K♦ on K♥ 10♥ 6♣. Keep **Pot before bets** at 400 chips. Compare **½ pot** with **Pot**.

| Opponent bet | Your call | Pot after calling | Equity needed | Your equity | Call EV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 200 | 800 | 25.0% | 26.5% | +11.7 chips |
| 400 | 400 | 1,200 | 33.3% | 26.5% | −82.4 chips |

Break-even equity is the call divided by the final pot you can win. Call EV is your expected payout minus the cost to call. The bet changes the price of continuing. Your chance of winning stays the same because the cards and opponent assumptions stayed fixed.

With two opponents each betting 200 into 400 and only 100 chips available to you, the main pot is 700 and the side pot is 200. Your call can win only the main pot. Sandbox uses card probabilities independently of betting behavior. For an estimate that uses bot actions, try a Play review.

### Try changing just the board

Choose **Pin result** on the example flop, then add the 2♦ on the turn. Your equity drops from 26.5% to 15.9%. Seven rivers win. The 2♥ and 6♥ would make your flush but give the opponent a full house. **Restore pinned scenario** brings back the cards, dealer, blinds, pot, stacks, bets and folds. The pin lasts while you stay in Sandbox.

Split pots count in proportion to each winner’s share. The calculator labels exhaustive results as exact and uses 10,000 repeatable simulations for larger scenarios. See the [Sandbox API](API.md#sandbox) for the enumeration rules.

## Play a practice hand

In **Play**, choose your name, starting chips and blinds. Set individual bot stacks if you want different buy-ins. Leave your seat and cards random or select either for the first hand. Seat 1 starts in the small blind, seat 2 in the big blind and seat 6 on the button. Enter amounts in whole chips. A raise is the total for the current street. Fold is available on your turn. If checking is free, you can confirm the fold or check instead.

Choose **Table mode** before dealing. Each bot keeps its personality across hands, pauses, button rotations and rebuys. The deck is shuffled independently of the lineup.

| Mode | Opponents |
| --- | --- |
| Mixed (default) | Each bot independently draws one of the six styles with equal probability. Styles can repeat. |
| Beginner | Each bot draws tight-passive or calling station with equal probability. |
| Aggressive | Each bot draws tight-aggressive, loose-aggressive or maniac with equal probability. |
| Hidden | Same independent draws as Mixed. Styles stay private during play and in reviews. |
| Custom | Choose each bot's style by name. Balanced is the default for each selector. |

Tight players enter fewer pots. Aggressive players raise more, calling stations continue with weaker hands, and maniacs can bet more than the pot. Each bot keeps its personality throughout the session. Play settings leave the Research notebook and its strategy simulation unchanged.

Choose a seat directly on the preview or use **Starting seat**. During your turn, **Hero equity** shows your estimated showdown share and, from the flop onward, your chance of being strictly ahead. Select a wager in **Action values** to preview the next bot's response. The buttons below the table play your move immediately. Choose **Bet** or **Raise** with the arrow for a custom amount. The history icon switches between analysis and the action log.

The live panel tests legal actions including half-pot and three-quarter-pot wagers, capped to legal totals. **Best EV** marks the highest estimate. The simulator samples opponent cards from practice ranges and plays out up to 384 continuations per move. Opponents can fold, call, reraise and bet on later streets. After your initial move, a balanced bot plays your seat. Close estimates can change with sampling noise.

**What the bots know**. A bot grades its own cards against the visible board, considers the price, stacks and public history, then chooses a legal move. It has no access to other hole cards, future cards, showdown equity or the analysis panel. The dealer resolves refunds, side pots and payouts.

**Table history** shows each player's preflop participation, preflop raises, postflop aggression, folds when facing a price, last result and net big blinds. Each hand starts with a snapshot of earlier completed hands, including immediate folds. The stats follow the player as the button rotates and survive rebuys. A new table starts fresh.

Bots apply more pressure if you frequently fold and may defend wider against your raises if you play aggressively. Small samples carry less weight. A loss can temporarily loosen a loose-aggressive player or tighten a tight-passive player. The effect of each result is capped at 10 BB and halves each hand. These are experimental practice rules. They do not establish how professional players respond to losses.

**Next hand** keeps your seat, slides the dealer button one place around the felt and deals fresh cards. Stacks carry over and busted seats rebuy at their original amounts. **New table** opens setup again. Refreshing the same tab resumes the current table while the local API process holds it in memory. **Pause** freezes the game, including bot actions and board deals, until you choose **Resume**.

**End game** asks for confirmation and opens a read-only session review. Select a hand, use the timeline or jump to your previous or next decision. Decision shortcuts stop immediately before the move. Step forward to see the action. The review shows cards as they were revealed. Ending mid-hand keeps the partial hand for review without dealing more cards or awarding its pot. Net chips and big blinds sum the changes across completed hands, excluding rebuys.

Choose **Save review** before leaving the session to keep a copy in PostgreSQL. Reopen it from **Saved hands** even after restarting the server. Without PostgreSQL you can still review the ended game in the current tab while it stays in memory.

## Simulate a Play decision

After **End and review**, use **Previous decision** or **Next decision** to stop just before a move you made. Choose **Adaptive betting** and click **Simulate decision**. This also works on practice reviews opened from **Saved hands**. Reviews use up to 768 betting simulations per move with the same sampled cards across alternatives. They use the visible lineup and the table history available at that decision. On Hidden tables, simulated personalities start equally likely and are weighted by prior public participation and raising rates.

The panel shows current lead after the flop, showdown odds, equity, the price of a call and estimated net chips for each tested action. It highlights your move and includes its exact bet size. Equity assumes every live hand reaches showdown and shares ties. Action values also account for side pots, odd chips, folds and uncalled chips.

Play analytics use a [range model trained on an earlier version of the practice bots](RANGE_MODEL.md). Each bot's earlier actions update its range. Your cards and the visible board remove impossible combinations, and the simulation excludes collisions across seats. These ranges remain approximate until evaluated against the new adaptive policy.

Select a **Fixed** call rate for a simpler comparison. After your bet or raise, opponents who can respond call independently at the chosen rate, regardless of cards or size. After your check or call, everyone checks or matches the outstanding price up to their stack. There are no further bets in this mode. A large raise can look especially profitable under these assumptions. The [simulation API](API.md#practice-decision-simulations) supports weighted ranges and custom wager totals.

## Explore a hand

- **Replay** opens on *Chasing Hearts on the Button*. Click the title to choose among four recorded hands from the [2019 Pluribus study](https://www.csd.cs.cmu.edu/news/carnegie-mellon-and-facebook-ai-beats-professionals-in-sixplayer-poker). Each starts at preflop, step 0, with the blinds posted. Step through with the arrow keys, scrub the timeline, or press Space to play and pause.
- **Last action** shows who won, the pot paid, any uncalled chips returned and the final stacks. Only cards shown at the recorded showdown are revealed. Rewinding hides them again. Edited hands can end in a win by folds, but a showdown with unknown cards has no recorded winner.
- **Try another line** by folding, checking, calling, betting or raising for the current seat. Original restores the recording. Choose New hand to pick hero's seat and cards and enter a hand manually.
- **Saved hands** restores the recorded public events, hero's cards and playback position. Saving creates a new copy in local PostgreSQL. Deletion requires confirmation.
- **Analysis** shows current lead, showdown share, likely opponent holdings, legal action values and support limits at hero's postflop decisions. Open Simulation settings to change hero's response to more aggression. Hidden opponent cards stay private.
- **Research** walks through a recorded river, logistic regression, XGBoost, PyTorch, GRU optimization and validation. Switch targets to compare forecasting a bet with estimating who leads. Choose a depth, inspect a fold or drag the epoch slider. The notebook links open the original experiments on GitHub. Switch to Strategy simulation to explore three hypothetical defenders. Simulated gains are conditional on assumptions. They cannot establish actual profitability.

## Development and verification

With the local application running, use a second terminal for the frontend and tests.

```sh
npm run dev --prefix web
npm run test:live --prefix web
.venv/bin/python -m unittest tests.test_api tests.test_library tests.test_play tests.test_simulation tests.test_range_v2
```

The Vite dev server proxies API requests to port 8000. The live React tests run in jsdom against the local backend and remove the test hands they create. The database integration test uses an isolated temporary cluster. Rebuild the production frontend after changes. If you build for the first time after starting the backend, restart it to mount the frontend.

## Research notebooks

See the [research checklist](RESEARCH_CHECKLIST.md) for all six phases and the [API guide](API.md) for input formats and scope. Use the project's virtual environment as the Jupyter kernel. Reproduce the research with the source data below. Rebuild the dashboard artifact with `.venv/bin/python -m src.dashboard_data` after generating the development tables from Notebooks 08, 09 (XGBoost), 12, 13, 13b, 14, 17, 22, 23 and 25.

## Replay a hand in Python

Open [02_replay.ipynb](notebooks/02_replay.ipynb) with the same kernel. It runs independently of notebook 01. Run through section 5, then change the frame number in `pause(8, viewer="p1")` to inspect the table after any action. Frame 0 starts with the blinds posted.

Section 6 builds `decision_df` for all 10,000 hands. Each row pairs the acting player's view before a decision with the action they took. Use `source_path` and `action_no` together to find that decision again. The replay uses recorded finishing stacks for payouts only.

Run `.venv/bin/python -m unittest discover -s tests -v` from the project folder to check the replay against the raw files.

## Data

The raw hands are the Pluribus subset of the [PHH dataset](https://github.com/uoftcprg/phh-dataset/tree/e01f44652afcbb6052a0af19beb1ed3eda80fea4/data/pluribus) from the 2019 Brown and Sandholm experiment. See DATA_LICENSE.txt. Treat data/raw as read-only. The included .gitignore keeps the virtual environment and data out of future Git commits. If you clone your own repository elsewhere, copy the upstream pluribus folder into data/raw.

[PHH action reference](https://phh.readthedocs.io/en/stable/required.html)
