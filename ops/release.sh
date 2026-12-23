#!/usr/bin/env bash
# Render by default. Explicit deployment is restricted to a named context and namespace.
set -euo pipefail
image=${1:?Pass the immutable GHCR image reference}
if ! [[ "$image" =~ ^ghcr\.io/[a-z0-9./_-]+@sha256:[a-f0-9]{64}$ ]]; then
  echo 'Expected ghcr.io/owner/image@sha256:<digest>' >&2
  exit 2
fi
render() {
  kubectl kustomize ops/k8s | sed "s|image: riverlens:local$|image: $image|"
}
case "${2:-render}" in
  render) render ;;
  deploy)
    : "${RIVERLENS_CONTEXT:?Specify an existing Kubernetes context}"
    k() { kubectl --context "$RIVERLENS_CONTEXT" --namespace riverlens-production "$@"; }
    k get secret riverlens-postgres registry-pull -o name
    render | k apply --dry-run=server -f -
    render | k apply -f -
    for service in worker api; do
      k rollout status "deployment/$service" --timeout=300s
    done
    ;;
  *) exit 2 ;;
esac
