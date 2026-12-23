# RiverLens · Poker ML

RiverLens combines a React poker replayer, FastAPI inference, PostgreSQL hand storage and an interactive research dashboard. It uses the trained Pluribus models in `artifacts/`. The four included replay examples and the dashboard run without the raw research dataset.

For Phases 4 and 5, follow the [Docker and Kubernetes lab](ops/README.md) to run a separate simulation worker, test failures and measure autoscaling. The [Phase 6 guide](ops/production.md) covers this Mac's local setup, MLflow, Prometheus, benchmarks and the private cloud release workflow. The native setup below works independently.

## Run the application

Use Python 3.11, Node.js 22.12 or newer and npm. From the project root on macOS or Linux, run

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
npm ci --prefix web
npm run build --prefix web
.venv/bin/python -m src.serve
```

Open the [interactive poker table](http://127.0.0.1:8000/#replay), [research dashboard](http://127.0.0.1:8000/#research), or [API documentation](http://127.0.0.1:8000/docs). To restart after setup, run only the last command. Stop with Ctrl+C.

The local launcher starts PostgreSQL on a private socket, stores its cluster under `.riverlens/postgres/` and stops it on exit. If a local pgserver wheel is unavailable, install `requirements.txt` instead and set `DATABASE_URL` to a dedicated PostgreSQL database where the application can create the `riverlens_hands` table. The API guide also covers running without a database. This single-user app has no login. Keep it on localhost.

## Explore a hand

- **Replay** starts with hand 100_45. Click the hand title to switch examples. Step through with the arrow keys, scrub the timeline, or press Space to play and pause.
- **Try another line** by folding, checking, calling, betting or raising for the current seat. Original restores the recording. Choose New hand to pick hero's seat and cards and enter a hand manually.
- **Saved hands** restores the recorded public events, hero's cards and playback position. Saving creates a new copy in local PostgreSQL. Deletion requires confirmation.
- **Analysis** shows current lead, showdown share, likely opponent holdings, legal action values and support limits at hero's postflop decisions. Open Simulation settings to change hero's response to more aggression. Hidden opponent cards stay private.
- **Research** compares model performance and calibration on development families. Switch to Strategy simulation to explore three hypothetical defenders. Simulated gains are conditional on assumptions. They cannot establish actual profitability.

## Development and verification

With the local application running, use a second terminal for the frontend and tests.

```sh
npm run dev --prefix web
npm run test:live --prefix web
.venv/bin/python -m unittest tests.test_api tests.test_library
```

The Vite dev server proxies API requests to port 8000. The live React tests run in jsdom against the local backend and remove the test hands they create. The database integration test uses an isolated temporary cluster. Rebuild the production frontend after changes. If you build for the first time after starting the backend, restart it to mount the frontend.

## Research notebooks

See the [research checklist](RESEARCH_CHECKLIST.md) for all six phases and the [API guide](API.md) for input formats and scope. Use the project's virtual environment as the Jupyter kernel. Reproduce the research with the source data below. Rebuild the dashboard artifact with `.venv/bin/python -m src.dashboard_data` after generating the development tables in Notebooks 17, 22, 23 and 25.

## Replay a hand in Python

Open [02_replay.ipynb](notebooks/02_replay.ipynb) with the same kernel. It runs independently of notebook 01. Run through section 5, then change the frame number in `pause(8, viewer="p1")` to inspect the table after any action. Frame 0 starts with the blinds posted.

Section 6 builds `decision_df` for all 10,000 hands. Each row pairs the acting player's view before a decision with the action they took. Use `source_path` and `action_no` together to find that decision again. The replay uses recorded finishing stacks for payouts only.

Run `.venv/bin/python -m unittest discover -s tests -v` from the project folder to check the replay against the raw files.

## Data

The raw hands are the Pluribus subset of the [PHH dataset](https://github.com/uoftcprg/phh-dataset/tree/e01f44652afcbb6052a0af19beb1ed3eda80fea4/data/pluribus) from the 2019 Brown and Sandholm experiment. See DATA_LICENSE.txt. Treat data/raw as read-only. The included .gitignore keeps the virtual environment and data out of future Git commits. If you clone your own repository elsewhere, copy the upstream pluribus folder into data/raw.

[PHH action reference](https://phh.readthedocs.io/en/stable/required.html)
