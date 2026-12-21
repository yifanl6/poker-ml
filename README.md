<<<<<<< HEAD
# Poker ML · Stage 1

Open the extracted **poker-ml** folder in VS Code. Install the Microsoft Python and Jupyter extensions. Use a Python 3.11 or newer interpreter for the built-in TOML reader.

In Terminal → New Terminal on macOS, run these commands from the folder containing requirements.txt.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open **notebooks/01_exploration.ipynb**. Use the kernel picker in the upper right to choose the project's .venv. Run the first cell with Shift + Enter. Your Python path should point inside the virtual environment, and the notebook should find 10,000 hands.

If an import fails, check the printed Python path against the result of running `which python` in the activated terminal. On a new terminal, reactivate with `source .venv/bin/activate`. You only need to create the environment once.

## Replay a hand

Open [02_replay.ipynb](notebooks/02_replay.ipynb) with the same kernel. It runs independently of notebook 01. Run through section 5, then change the frame number in `pause(8, viewer="p1")` to inspect the table after any action. Frame 0 starts with the blinds posted.

Section 6 builds `decision_df` for all 10,000 hands. Each row pairs the acting player's view before a decision with the action they took. Use `source_path` and `action_no` together to find that decision again. The replay uses recorded finishing stacks for payouts only.

Run `.venv/bin/python -m unittest discover -s tests -v` from the project folder to check the replay against the raw files.

## Data

The raw hands are the Pluribus subset of the [PHH dataset](https://github.com/uoftcprg/phh-dataset/tree/e01f44652afcbb6052a0af19beb1ed3eda80fea4/data/pluribus) from the 2019 Brown and Sandholm experiment. See DATA_LICENSE.txt. Treat data/raw as read-only. The included .gitignore keeps the virtual environment and data out of future Git commits. If you clone your own repository elsewhere, copy the upstream pluribus folder into data/raw.

[PHH action reference](https://phh.readthedocs.io/en/stable/required.html)
=======
# river_lens
>>>>>>> f59f07c5653e524ef0aa9f000c9f4d2860488e96
