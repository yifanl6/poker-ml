"""Current Hold'em strength and showdown equity against one random opponent."""

from itertools import combinations
from random import Random

import eval7

from src.replay import SEATS, decisions, parse_cards, read_hand, replay_hand

DECK = {str(card): card for card in eval7.Deck().cards}


def card_strings(cards):
    """Normalize PHH text, card names or eval7 cards to a tuple of names."""
    if isinstance(cards, str):
        return parse_cards(cards) if cards else ()
    return tuple(str(card) for card in cards)


def known_cards(hero, board):
    """Validate just the cards visible to the hero."""
    hero, board = card_strings(hero), card_strings(board)
    if len(hero) != 2 or len(board) not in (0, 3, 4, 5):
        raise ValueError("Expected two hole cards and a board of 0, 3, 4 or 5 cards")
    known = hero + board
    if len(set(known)) != len(known) or not set(known).issubset(DECK):
        raise ValueError(f"Invalid or duplicate cards in {known}")
    return hero, board


def hand_score(hole, board):
    """Rank the best five cards available now. A higher score wins."""
    hole, board = known_cards(hole, board)
    if not board:
        raise ValueError("Current strength requires at least the flop")
    return eval7.evaluate([DECK[name] for name in hole + board])


def opponent_hands(hero, board=()):
    """Every unordered pair that is possible from the hero's perspective."""
    hero, board = known_cards(hero, board)
    unseen = [name for name in DECK if name not in hero + board]
    return combinations(unseen, 2)


def hand_strength(hero, board):
    """Count wins, ties and losses on this board against a uniform pair."""
    hero, board = known_cards(hero, board)
    score = hand_score(hero, board)
    community = tuple(DECK[name] for name in board)
    wins = ties = losses = 0
    for first, second in opponent_hands(hero, board):
        other = eval7.evaluate((DECK[first], DECK[second]) + community)
        if score > other:
            wins += 1
        elif score == other:
            ties += 1
        else:
            losses += 1
    total = wins + ties + losses
    return {
        "wins": wins, "ties": ties, "losses": losses,
        "p_ahead": wins / total, "p_tie": ties / total, "p_behind": losses / total,
        "strength": (wins + 0.5 * ties) / total,
    }


def actual_result(hero, board, opponent):
    """Training target only. Compare the two holdings at this moment."""
    hero, board = known_cards(hero, board)
    opponent = card_strings(opponent)
    if set(hero).intersection(opponent):
        raise ValueError("Two players cannot hold the same card")
    ours = hand_score(hero, board)
    theirs = hand_score(opponent, board)
    if ours == theirs:
        return "tie"
    return "ahead" if ours > theirs else "behind"


def showdown_equity(hero, board=(), *, trials=None, seed=42):
    """Expected pot share at the river. Enumerate postflop or sample with a seed."""
    hero, board = known_cards(hero, board)
    unseen = tuple(DECK[name] for name in DECK if name not in hero + board)
    ours = tuple(DECK[name] for name in hero)
    community = tuple(DECK[name] for name in board)
    missing = 5 - len(board)
    points = total = 0

    if trials is not None:
        if not isinstance(trials, int) or trials <= 0:
            raise ValueError("Use a positive integer for trials")
        rng = Random(seed)
        for _ in range(trials):
            draw = rng.sample(unseen, 2 + missing)
            final = community + tuple(draw[2:])
            a = eval7.evaluate(ours + final)
            b = eval7.evaluate(tuple(draw[:2]) + final)
            points += (a > b) + 0.5 * (a == b)
        return points / trials

    if not board:
        raise ValueError("For preflop equity, specify trials for Monte Carlo")
    # Each possible final board leaves exactly 45 cards for the opponent.
    for runout in combinations(unseen, missing):
        final = community + runout
        a = eval7.evaluate(ours + final)
        remaining = [card for card in unseen if card not in runout]
        for pair in combinations(remaining, 2):
            b = eval7.evaluate(pair + final)
            points += (a > b) + 0.5 * (a == b)
            total += 1
    return points / total


def training_rows(hand):
    """One postflop row per decision and active opponent, before the action."""
    frames = replay_hand(hand)
    cache = {}
    for row in decisions(hand, frames):
        hero, board = row["hole_cards"], row["board"]
        if not board:
            continue
        # The next betting action is another prediction task, never a feature.
        row.pop("label")
        key = (hero, board)
        if key not in cache:
            cache[key] = hand_strength(hero, board)
        before = frames[row["action_no"] - 1].state
        for seat in row["active"]:
            if seat == row["actor"]:
                continue
            hidden = before.holes[SEATS.index(seat)]
            result = actual_result(hero, board, hidden)
            yield {
                **row, **cache[key], "opponent": seat,
                "opponent_player": before.players[SEATS.index(seat)],
                "n_opponents": len(row["active"]) - 1,
                "target_result": result,
                "target_ahead": int(result == "ahead"),
            }


def all_training_rows(data_dir):
    """Stream a folder of PHH histories while retaining source identifiers."""
    for path in sorted(data_dir.rglob("*.phh")):
        yield from training_rows(read_hand(path, data_dir))
