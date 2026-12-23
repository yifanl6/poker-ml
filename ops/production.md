# Phase 6 · Production engineering

## Local lab on this Mac

The native server on 8000 stays independent. In a new terminal at the project root, select the dedicated Docker configuration before using the lab commands.

```sh
source ops/mac-env.sh
docker compose --profile monitoring ps
bash ops/cluster.sh status
```

This shell points at the Colima profile named `riverlens`. The per-project Docker config and generated Compose password live under the ignored `.riverlens/` directory. Keep the same password while using the Compose database volume. On a different machine, follow the [standard Docker and Kubernetes lab](README.md).

If the VM is stopped, restart the services in order.

```sh
source ops/mac-env.sh
colima start riverlens --activate=false
docker compose --profile monitoring up -d --wait
minikube start -p riverlens-lab --keep-context
bash ops/cluster.sh forward
```

The last command occupies the terminal. Use it only when port 8020 is free. Open the [Compose app](http://127.0.0.1:8010/) and [Minikube app](http://127.0.0.1:8020/) separately. Each has its own PostgreSQL database.

To release CPU and RAM, stop the forward, then run the following. This preserves images and data.

```sh
source ops/mac-env.sh
docker compose --profile monitoring stop
bash ops/cluster.sh stop
colima stop riverlens
```

## Model versioning

[MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow/) records versions of the complete analysis engine. It stores the GRU ensemble and the range, response and sizing bundles together with the Python code and runtime requirements. The registry uses [local SQLite](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/) and an ignored artifact directory. It does not ingest raw hands, saved games or training data.

The registry interpreter on this Mac is `.riverlens/ml/bin/python`. It has a local path reference to the existing project environment so the large scientific packages can be reused. For an independent installation, use Python 3.11 with `requirements-registry.txt` in a fresh environment.

```sh
export MLFLOW_ENABLE_TELEMETRY=false
.riverlens/ml/bin/python -m ops.registry
.riverlens/ml/bin/mlflow server --backend-store-uri "sqlite:///$PWD/.riverlens/registry/mlflow.db" --host 127.0.0.1 --port 5050 --workers 1 --no-serve-artifacts
```

Open [MLflow](http://127.0.0.1:5050/) and choose Models → RiverLens. Registration reuses the version when both the code and model digests match. The alias `verified` moves only after a saved model reproduces a complete reference analysis. This checks reproducibility. It does not establish predictive quality on new data.

The API and worker load the frozen files inside their image. A registry alias change cannot silently swap running models. Compare the registered `bundle_sha256` tag to `bundle_id` at [API health](http://127.0.0.1:8010/health). The code digest covers Python sources and runtime requirements separately.

## Monitoring

The optional Compose profile runs [Prometheus](https://prometheus.io/docs/prometheus/latest/installation/) on loopback port 9090. It discovers API and worker addresses through Docker DNS every ten seconds. It keeps up to 12 hours of samples with a 128 MB retention setting. Check [targets](http://127.0.0.1:9090/targets), [alerts](http://127.0.0.1:9090/alerts) and [queries](http://127.0.0.1:9090/query). These rules are local. No external notification channel is configured.

```promql
sum by (role, status) (rate(riverlens_requests_total{route="/v1/analyze"}[5m]))
```

```promql
histogram_quantile(0.95, sum by (le, role) (rate(riverlens_request_seconds_bucket{route="/v1/analyze"}[5m])))
```

Each container emits JSON request logs to stdout or stderr. Inspect them with `docker compose logs --tail 30 api worker`. Requests have separate IDs per service. Logs and metrics use route templates, with no body, cards, query string or saved-hand identifiers. Probes and metric scrapes are excluded. In Kubernetes the services expose `/metrics` internally. Configure the cluster's collector separately.

## Benchmark and recovery

See the [local benchmark and recovery report](benchmark.md) for measured results. To run the live frontend checks against either stack, set `TEST_API_PORT=8010` or `TEST_API_PORT=8020` before `npm run test:live --prefix web`.

```sh
python3 ops/probe.py load --port 8010 --seconds 30 --clients 4 --report .riverlens/compose.json
python3 ops/probe.py load --port 8020 --seconds 30 --clients 4 --report .riverlens/cluster.json
```

Each run performs a warm-up and repeats the same public hand with 2,048 trials. The client checks every result against the warm-up and exits unsuccessfully on errors. Use `--max-p95-ms` with your chosen latency budget to add a performance gate. Compare only matched runs with the same host, model digest, duration, client count and replica count. Port forwarding adds overhead. Use the longer [scaling exercise](README.md) to test elasticity.

## Private cloud deployment

The [workflow](../.github/workflows/services.yml) runs Docker integration tests on pushes and pull requests. Manual dispatch adds the Minikube recovery and scale-out checks. Deployment is off by default. No cloud credentials are stored here.

For a future release, prepare an existing Linux AMD64 Kubernetes cluster with Metrics Server, a namespace named `riverlens-production`, and a dedicated PostgreSQL database. In that namespace, configure a `riverlens-postgres` Secret with key `url` containing the database connection URL, and a `registry-pull` Secret for GHCR. Use a private namespace with restricted network access. The application has no user authentication. The cloud configuration exposes only ClusterIP services.

In GitHub, restrict the production environment to approved reviewers and the main branch. Configure a namespace-scoped kubeconfig in the environment secret `KUBE_CONFIG_B64` and its context name in the environment variable `RIVERLENS_CONTEXT`. The workflow needs permission to write the repository's GHCR package. Review its visibility before publishing.

A future manual run on main with `deploy` selected tests the release image, publishes it and rolls out the immutable digest. The release script checks for required Secrets and runs a server-side dry run first. It waits for both Deployments. Inspect the recorded image digest and smoke-test the deployment over a private port forward. To roll back, redeploy a previously verified digest with the same script. No step provisions a managed database or public ingress.

Render the manifests locally without contacting a cloud provider.

```sh
bash ops/release.sh "ghcr.io/example/riverlens@sha256:$(printf %064d 0)"
```
