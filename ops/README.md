# RiverLens infrastructure lab

The lab uses the same frontend and the same analysis function as the local app. It adds a network boundary so you can see what happens when simulation is slow, unavailable or scaled out. All examples run from the project root.

| Role | What it owns | What to observe |
| --- | --- | --- |
| API | React files, replay, GRU predictions, research and saved hands | Replay and prediction still work during worker outages |
| Worker | One CPU analysis at a time, including equity and expected value | Seeded results stay the same when a worker is replaced |
| PostgreSQL | Saved hands | Records survive API and worker restarts |

The browser calls the API. The API resolves `worker:8000` for analysis and `db:5432` for saved hands. Neither internal service publishes a host port. These examples assume a private, single-user machine. The native app on 8000, Compose on 8010 and Minikube on 8020 have separate databases.

## Phase 4 · Docker

Use a running Linux Docker engine with Compose v2 supporting `--wait`. The probe needs only Python 3.11 or later. Before starting, check free disk space for images, build cache and the Docker VM. [Minikube's prerequisites](https://minikube.sigs.k8s.io/docs/start/) include 20 GB of free space. Leave additional room for the ML image.

### 1. Build an image and test it

The Dockerfile builds the UI and Python environment separately. The runtime uses an unprivileged user, the [CPU PyTorch wheel](https://download.pytorch.org/whl/cpu/torch/) and the existing development artifacts. On Linux ARM64, pip builds [eval7 v0.1.11](https://github.com/julianandrews/pyeval7/tree/v0.1.11) from a pinned archive. The build context excludes raw data, notebooks, local databases, secrets and the virtual environment.

```sh
docker build --target test -t riverlens:test .
docker run --rm riverlens:test
docker build --target app -t riverlens:local .
docker image ls riverlens
```

The test image runs the API and worker tests in memory. A native database test skips when pgserver is absent. The next step exercises real PostgreSQL. The app image starts FastAPI by default. Overriding its command with `src.worker:app` starts only the private worker. Sharing an image keeps model versions identical.

### 2. Connect the three services

Create a random local database password once. If an existing `.env` file has other settings, preserve it. Use the same password for the life of the Compose database volume.

```sh
(umask 077; touch .env; grep -q '^RIVERLENS_DB_PASSWORD=' .env || printf '\nRIVERLENS_DB_PASSWORD=%s\n' "$(openssl rand -hex 24)" >> .env)
docker compose config --quiet
docker compose build api
docker compose up -d --wait
docker compose ps
python3 ops/probe.py smoke
```

Visit the [Compose app](http://127.0.0.1:8010/) or [health endpoint](http://127.0.0.1:8010/health). The probe checks the pot, actor, two identical seeded simulations and a save/read/delete cycle for its own test hand. Inspect `docker compose logs --tail 50 api worker` if it fails.

### 3. Observe failures and add capacity

```sh
python3 ops/probe.py load --clients 4 --seconds 20
docker compose stop worker
python3 ops/probe.py offline
docker compose up -d --wait --scale worker=2
python3 ops/probe.py smoke
python3 ops/probe.py load --clients 4 --seconds 20
docker compose down
```

Compare successful requests per second and p95 latency with the same hand, trials and concurrency. Compose DNS can return multiple worker addresses. Request distribution can be uneven. The offline check expects 503 or 504 for analysis while replay and prediction stay usable. The final command preserves the named database volume.

## Phase 5 · Kubernetes

Install Minikube, kubectl and OpenSSL. Use the same Docker engine, with at least three CPUs and enough memory for a 5 GiB node plus Docker overhead. Use an unused profile named `riverlens-lab`. The script targets that profile and the `riverlens` namespace explicitly. It [preserves the current context](https://minikube.sigs.k8s.io/docs/commands/start/) and [loads the local image](https://minikube.sigs.k8s.io/docs/commands/image/) into the node. There is no registry push.

### 1. Deploy and inspect service discovery

```sh
bash ops/cluster.sh up
bash ops/cluster.sh forward
```

Leave the forward running. Open the [cluster app](http://127.0.0.1:8020/) and use another terminal for the remaining commands.

```sh
python3 ops/probe.py smoke --port 8020
kubectl --context riverlens-lab -n riverlens get services,endpointslices
bash ops/cluster.sh status
```

A Service keeps a stable name while the endpoints change as pods come and go. Metrics Server can take a few minutes to start. Run `up` again after code changes. The script tags the image by its ID so the Deployments roll forward on a rebuild.

### 2. Test failure recovery

```sh
bash ops/cluster.sh recovery
```

This command deliberately deletes one worker pod in the lab. It waits for a replacement and repeats the application checks. Compare pod names before and after. With one worker, requests may fail during replacement. PostgreSQL uses a persistent volume and a single replica. This exercise does not provide database failover.

### 3. Exercise autoscaling

In a separate terminal watch the [HorizontalPodAutoscaler](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale-walkthrough/).

```sh
kubectl --context riverlens-lab -n riverlens get hpa worker --watch
```

Then run the bounded load check.

```sh
bash ops/cluster.sh scale
bash ops/cluster.sh cooldown
```

Start with one ready worker. The script waits for CPU metrics, sends six concurrent streams for 150 seconds and fails if any request fails or fewer than two workers are ready at the end. Each worker requests 500 millicores. The target is 65% of that request, about 325 millicores per pod. The maximum is three workers. Watch for scale-down after demand stops and the 90-second stabilization window passes. Record replica counts, throughput, errors and latency percentiles. The measurements include forwarding and API overhead.

Stop forwarding with Ctrl+C and run `bash ops/cluster.sh stop` to stop the cluster and preserve its data.

## Automation

The [services workflow](../.github/workflows/services.yml) builds the image, tests Compose, runs the live frontend checks and verifies recovery on pushes and pull requests. A manual run also starts Minikube on a disposable runner for the pod replacement and autoscaling checks. No workflow publishes an image or deploys to a remote environment.
