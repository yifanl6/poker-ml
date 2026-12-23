# Local verification · 22 December 2026

## Analysis throughput

All tests used the same nine public actions from hand 100_45, hero A♥ 8♥ and 2,048 samples per analysis. After one warm-up, each virtual client issued its next request as soon as the previous one finished. The harness compared every response against the full seeded result. Measurements include network and serialization time.

| Deployment | Clients | Seconds | Correct responses | Requests/s | Median | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Compose, one worker | 4 | 20.2 | 295 / 295 | 14.61 | 233.7 ms | 555.2 ms | 1,212.6 ms |
| Compose, two workers | 4 | 20.1 | 503 / 503 | 25.03 | 144.8 ms | 309.1 ms | 461.0 ms |
| Minikube, autoscaling | 6 | 150.1 | 2,049 / 2,049 | 13.65 | 350.3 ms | 1,317.7 ms | 2,568.8 ms |

The second Compose worker raised throughput by 71% and reduced p95 latency by 44% in this pair of short runs. Repeat with a representative mix of hands, randomized trial order and longer windows before using these figures for capacity planning. The Minikube run used more concurrent clients, a kubectl port forward and a changing replica count. It tests scaling and response consistency under load.

## Recovery and reproducibility

- With the Compose worker stopped, analysis returned a service error and replay and prediction stayed available. The full smoke check passed again after restart.
- The Kubernetes Deployment replaced a deleted worker. The autoscaler then increased the worker count from one to three when CPU demand exceeded the target. It returned to one ready worker after the test.
- The database volume retained a temporary replay through a PostgreSQL pod restart. Immediately after rollout the library returned HTTP 503. A subsequent read recovered the saved hand and the test removed it. Saved hands can be briefly unavailable during a restart.
- MLflow version 1 loaded in an isolated process outside the source tree. It returned the same showdown equity (0.459228515625) and best eligible move as both deployments. The model fingerprint was `5d8eaede0fe21518e35fce1ad67de946984270cfa35b879204957d42d635e79b`.
- Both Prometheus scrape targets reported healthy. All three alert definitions passed configuration checks.
- The cloud manifests passed Kubernetes server-side dry run in the local lab. No hosted runner, production registry or cloud cluster was used.

## Reproduction

The machine used Apple Silicon with 16 GiB RAM. Colima had four virtual CPUs and 7 GiB RAM. Minikube used three CPUs and 5 GiB inside the same VM. The lab shared resources with other applications. Start with the [local setup](production.md).

```sh
source ops/mac-env.sh
for workers in 1 2; do
  docker compose --profile monitoring up -d --no-deps --wait --scale worker="$workers" worker
  python3 ops/probe.py smoke
  python3 ops/probe.py load --port 8010 --seconds 20 --clients 4 --report ".riverlens/benchmark-$workers.json"
done
docker compose --profile monitoring up -d --no-deps --wait --scale worker=1 worker
bash ops/cluster.sh scale
bash ops/cluster.sh cooldown
```
