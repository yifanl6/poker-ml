# Phase 7 · Play analysis performance

On the 0.1 vCPU test container, preflop equity was ready after 109 ms. The complete calculation took 594 ms, down from 4,295 ms. The same four seeded reports matched the baseline byte for byte after JSON key sorting. The comparison covers all equity estimates, legal moves, EVs, uncertainty estimates and response rates in those reports.

## Measurements

| Decision | Previous full report | Equity ready | New full report | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Preflop, six players | 4,295 ms | 109 ms | 594 ms | 7.2× |
| Flop, three players | 1,806 ms | 105 ms | 404 ms | 4.5× |
| Turn, three players | 1,403 ms | 101 ms | 300 ms | 4.7× |
| River, three players | 895 ms | 6 ms | 203 ms | 4.4× |

These are median server computation times from five requests after a warm-up at each cutoff. The baseline is commit `e722d1b`. Both runs used Linux ARM64 on the same Mac, 0.1 vCPU, 240 MiB RAM and no swap. The four decisions come from one synthetic hand with pocket aces, a fixed board seed and five balanced bots. Each run bypassed the HTTP cache. Peak container memory was 88.2 MiB before and 87.6 MiB after. The timings exclude network latency, proxy buffering, other requests and browser rendering. A single hand does not establish production latency across all tables.

The baseline only returned a complete report. Both versions sample 2,048 deals for equity unless exact enumeration applies. The betting calculation runs 384 continuations per non-fold action and shares draws across moves. Folding has zero incremental value. Reviews still run up to 768 continuations per non-fold action.

### Delivery over HTTP

A separate test read both lines from the running FastAPI service over localhost under the same CPU and RAM limits. Each trial used a fresh table with the same preflop setup. After one warm-up, five trials had median delivery times of 199 ms for equity, 698 ms for the complete report and 94 ms for a repeated request at the same revision. One complete report took 2.50 seconds. The first cold request took 1.18 seconds. Peak usage was 94.2 MiB with zero out-of-memory events. These are local container measurements. Northflank's proxy and public network can add latency.

## What changed

- One preflop profile showed 37,798 legal-action calculations for 18,323 bot decisions. The compiled Cython loop tracks six stacks, street commitments, pending seats and raise rights without allocating a full table or recording a display log for each branch.
- Both engines call the same policy with the same random streams. Only the acting player's own cards and the exposed board enter card grading. A rank lookup replaces repeated straight-draw searches. Grades are reused across alternatives on the same simulated street. Side pots still use the regular settlement code.
- Live analysis carries opponent probabilities as arrays indexed by holding. This removes conversions between card strings, DataFrames and numerical indices.
- Play streams equity first. The client can act before EV arrives. Each game retains one finished result for its current revision. A move, pause or new hand clears it. The Python fallback uses the same two-stage API.

## Reproduce

Build the current image, then use the current benchmark script with each image. To compare an older checkout, tag its app image separately and substitute that tag in the second command.

```sh
docker build --target app -t riverlens:phase7 .
docker run --rm -i --memory 240m --memory-swap 240m --cpus 0.1 \
  --entrypoint python riverlens:phase7 - --repeat 5 < ops/benchmark_play.py
```

For source installs, use a C compiler and Python 3.11 headers. Rebuild the extensions after editing the policy or simulation sources. The Docker build does this automatically. Without the extensions a fresh checkout uses Python.

```sh
.venv/bin/python -m pip install Cython==3.1.6 setuptools
.venv/bin/python ops/build_betting.py build_ext --inplace
.venv/bin/python -m unittest discover -s tests -p test_fast_play.py -v
.venv/bin/python -m ops.benchmark_play --repeat 5 --profile
```

Compare the SHA-256 field for each street across images. Run the profiler separately from the CPU-limited timing experiment. Profiling adds overhead.

## Browser computation

Keep calculation on the server for now. At most five opponent ranges occupy 53,040 bytes as dense 64-bit probabilities before framing or compression. A browser worker would need those inputs or its own range estimator, a compatible hand evaluator and reproducible sampling. Moving only the equity calculation would leave the longer betting calculation on the server. Streaming already exposes the first result in about a tenth of a second in this test. Revisit WebAssembly if concurrent demand causes sustained queueing, or offline play becomes a goal. No browser-side simulation was benchmarked.
