#!/usr/bin/env bash
# Run from the project root. All Kubernetes commands target this named local lab.
set -euo pipefail
profile=riverlens-lab
k() { kubectl --context "$profile" --namespace riverlens "$@"; }

case "${1:-}" in
  up)
    minikube start -p "$profile" --keep-context --driver=docker --cpus="${LAB_CPUS:-3}" --memory=5120 --addons=metrics-server
    k create namespace riverlens --dry-run=client -o yaml | k apply -f -
    if [[ -z "$(k get secret database --ignore-not-found -o name)" ]]; then
      k create secret generic database --from-literal=password="$(openssl rand -hex 24)"
    fi
    k apply -f ops/k8s/database.yaml
    k rollout status deployment/db --timeout=240s
    docker build --target app -t riverlens:local .
    # A new tag per image updates the pod template even on subsequent runs.
    id=$(docker image inspect riverlens:local --format '{{.Id}}')
    image="riverlens:${id#sha256:}"
    docker tag riverlens:local "$image"
    minikube -p "$profile" image load "$image"
    for name in worker api; do
      sed "s/riverlens:local/$image/g" "ops/k8s/$name.yaml" | k apply -f -
      k rollout status "deployment/$name" --timeout=240s
    done
    k get pods,services,hpa
    ;;
  forward)
    exec kubectl --context "$profile" --namespace riverlens port-forward --address 127.0.0.1 service/api 8020:8000
    ;;
  status)
    k get pods,services,hpa
    k top pods
    ;;
  recovery)
    # Only disrupt a single worker in this local profile, never the database.
    python3 ops/probe.py smoke --port 8020
    old=$(k get pod -l app=worker -o jsonpath='{.items[0].metadata.name}')
    k delete pod "$old" --timeout=90s
    k rollout status deployment/worker --timeout=180s
    k wait --for=condition=Ready pod -l app=worker --timeout=180s
    k get pods -l app=worker
    python3 ops/probe.py smoke --port 8020
    ;;
  scale)
    python3 ops/probe.py smoke --port 8020
    k wait hpa/worker --for=condition=ScalingActive --timeout=240s
    before=$(k get deployment worker -o jsonpath='{.status.readyReplicas}')
    if [[ "$before" != 1 ]]; then
      echo "Wait for one idle worker before running the scale check." >&2
      exit 1
    fi
    python3 ops/probe.py load --port 8020 --clients 6 --seconds 150 --report .riverlens/benchmark-kubernetes.json
    k get hpa,pods
    after=$(k get deployment worker -o jsonpath='{.status.readyReplicas}')
    if [[ "$after" -lt 2 ]]; then
      echo "No scale-out observed. Inspect kubectl describe hpa and resource usage." >&2
      exit 1
    fi
    ;;
  cooldown)
    k wait --for=jsonpath='{.status.currentReplicas}'=1 hpa/worker --timeout=360s
    k wait --for=jsonpath='{.status.readyReplicas}'=1 deployment/worker --timeout=120s
    k get hpa,pods
    ;;
  stop)
    minikube stop -p "$profile"
    ;;
  *)
    echo 'Usage: bash ops/cluster.sh up|forward|status|recovery|scale|cooldown|stop' >&2
    exit 2
    ;;
esac
