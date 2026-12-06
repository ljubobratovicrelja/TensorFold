#!/usr/bin/env bash
# A/B the QSA indexer width on the served checkpoint: default 2048 vs 8192 tokens,
# one 200k-token prompt, one needle, one server per arm on :8099.
# The live :8005 unit is stopped for the run and restarted on exit, whatever happens.
set -uo pipefail

BIN=/home/relja/Projects/TensorFold/.worktrees/indexer-top-k/zig-out/native/bin/tensorfold-native
MODEL=/home/relja/Models/qwen4-35b-nvfp4
ROOT=/home/relja/Projects/TensorFold/.worktrees/indexer-top-k/runs/qsa-topk-2026-12-06
HARNESS=/home/relja/Projects/TensorFold/.worktrees/indexer-top-k/tools/qsa_topk_bench.py
mkdir -p "$ROOT"
RESULTS="$ROOT/results.jsonl"
: > "$RESULTS"

export TENSORFOLD_MEMORY_RESERVE_GIB=9
export TENSORFOLD_NO_UPDATE_CHECK=1
export FLASHNEXT_LOAD_LIMIT_GB=95
export TF_QWEN_REQUEST_STARTS=1

wait_health() {
    for _ in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:8099/health" >/dev/null; then return 0; fi
        sleep 2
    done
    return 1
}

stop_server() {
    if [[ -n "${SRV_PID:-}" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill -TERM "$SRV_PID"
        for _ in $(seq 1 60); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -KILL "$SRV_PID" 2>/dev/null || true
    fi
    SRV_PID=""
    sleep 3
}

restore_live() {
    stop_server
    systemctl --user start dgx-qwen4.service
}

arm() {
    local label="$1" extra="${2:-}"
    echo "=== arm $label extra='$extra' $(date +%T)"
    # shellcheck disable=SC2086
    "$BIN" serve "$MODEL" --host 0.0.0.0 --port 8099 --name qwen4-35b-a3b --alias qwen-3.6-35b \
        --context 262144 --parallel 1 --kv-cache fp8 --max-tokens 256 \
        --temperature 0 --top-k 1 --top-p 1 --prompt-seed --no-thinking --prompt-cache-gib 10 \
        $extra >>"$ROOT/server-$label.log" 2>&1 &
    SRV_PID=$!
    if ! wait_health; then echo "arm $label: server never became healthy"; stop_server; return 1; fi
    echo "=== arm $label healthy, QSA line:"
    grep -m1 'QSA selects' "$ROOT/server-$label.log" || true
    python3 "$HARNESS" --port 8099 --label "$label" --repeats 3 --out "$RESULTS"
    local rc=$?
    stop_server
    return $rc
}

trap 'restore_live' EXIT

systemctl --user stop dgx-qwen4.service
sleep 5

arm default2048 ""
arm top8192 "--indexer-top-k 8192"

restore_live
trap - EXIT
echo "=== done $(date +%T)"
