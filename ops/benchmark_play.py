"""Reproducible public Play cutoffs. Run with python -m ops.benchmark_play."""
import argparse
import cProfile
import hashlib
import json
import pstats
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter, process_time

from src.api import AnalysisService
from src.play import Hand
from src.profiles import new_profiles, snapshots
from src import simulation


def cutoffs():
    # Same six seats, buttons, blinds, histories and random streams on every run.
    profiles = snapshots(new_profiles())
    styles = {f"p{i}": "balanced" for i in (1, 2, 4, 5, 6)}
    h = Hand([10000] * 6, 50, 100, 2, "AsAd", rng=Random(42), profiles=profiles)
    frames = []

    def record():
        frame = h.view()
        events = frame.pop("events")
        frames.append(frame)
        return dict(frames=frames.copy(), events=events, profiles=profiles)

    yield "preflop", record(), styles
    for move in ("call", "fold", "fold", "fold", "call", "check"):
        h.act(move)
        record()
    for street in ("flop", "turn", "river"):
        h.advance()
        record()
        h.act("check")
        record()
        h.act("check")
        yield street, record(), styles
        h.act("check")
        record()


def run(count, profile=False):
    service = AnalysisService()  # Include loaded models in the memory budget.
    for street, hand, styles in cutoffs():
        def analyze():
            return simulation.live_analysis(hand, styles=styles)
        expected = analyze()
        elapsed, cpu, equity = [], [], []
        for _ in range(count):
            start, cpu_start = perf_counter(), process_time()
            if hasattr(simulation, "live_stages"):
                stages = simulation.live_stages(hand, styles)
                next(stages)
                equity.append(perf_counter() - start)
                actual = next(stages)
            else:
                actual = analyze()
            elapsed.append(perf_counter() - start)
            cpu.append(process_time() - cpu_start)
            if expected != actual:
                raise AssertionError("Inconsistent seeded result")
        digest = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        print(json.dumps(dict(street=street, n=count, cpu_ms=round(median(cpu)*1000, 1),
                              full_ms=round(median(elapsed)*1000, 1), sha256=digest,
                              equity_ms=round(median(equity)*1000, 1) if equity else None)), flush=True)
        if profile and street == "preflop":
            profiler = cProfile.Profile()
            profiler.runcall(analyze)
            pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(15)
    peak = Path("/sys/fs/cgroup/memory.peak")
    if peak.exists():
        print("Peak MiB", round(int(peak.read_text()) / 2**20, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    run(args.repeat, args.profile)
