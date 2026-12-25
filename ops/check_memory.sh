#!/usr/bin/env bash
# Exercise the standalone production image below a 256 MB service limit (244 MiB).
set -euo pipefail
cd "$(dirname "$0")/.."
container=$(docker run -d --memory 240m --memory-swap 240m -p 127.0.0.1::8000 "${1:-riverlens:local}")
cleanup() {
    if [[ "$?" != 0 ]]; then
        docker inspect -f '{{json .State}}' "$container"
        docker logs --tail 30 "$container"
    fi
    docker rm -f "$container" >/dev/null
}
trap cleanup EXIT
address=$(docker port "$container" 8000/tcp)
curl --retry 25 --retry-delay 1 --retry-all-errors --fail -s "http://$address/health"
echo
python3 - "${address##*:}" <<'PY'
import sys
from concurrent.futures import ThreadPoolExecutor
from ops.probe import call, check, HAND

port = int(sys.argv[1])
health = call(port, "/health")
check(health["gru_models"] == {"target_ahead": 3, "target_bet": 3}, "Missing models")
check(call(port, "/v1/analyze", HAND)["values"], "Analysis failed")
actions = ["p3 f", "p4 cbr 210", "p5 f", "p6 f", "p1 cc", "p2 f", "d db 7d5h9d"]
for target in ["target_bet", "target_ahead"]:
    prediction = call(port, "/v1/predict", dict(hero="p4", cards="Ah4h", actions=actions))
    check(prediction["gru"]["target"] == target, "GRU inference failed")
    actions.append("p1 cbr 230")
game = call(port, "/v1/play", dict(seat="p3", cards="AsAd"))
path = "/v1/play/" + game["id"]
check(call(port, path + "/insights?revision=0")["values"], "No live action values")
for rev, action in enumerate(["call", "end"]):
    call(port, path + "/step", dict(action=action, revision=rev))
review = dict(hand_number=1, cursor=0, trials=20000, range_mode="bots")
with ThreadPoolExecutor(2) as pool:
    jobs = [pool.submit(call, port, path + "/simulate", review) for _ in range(2)]
    check(call(port, "/v1/sandbox", dict(hero=["Ah", "Kd"], opponents=[None] * 5))["deals"],
          "Sandbox failed")
    for job in jobs:
        check(job.result()["paths"] == 768, "Missing adaptive betting paths")
check(call(port, "/health") == health, "Health changed during memory check")
PY
docker exec "$container" sh -c 'if test -r /sys/fs/cgroup/memory.peak; then
    echo "Peak bytes $(cat /sys/fs/cgroup/memory.peak)"
    cat /sys/fs/cgroup/memory.events
    grep -q "^oom 0$" /sys/fs/cgroup/memory.events
fi'
