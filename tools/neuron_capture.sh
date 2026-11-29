#!/usr/bin/env bash
# neuron_capture.sh — overnight neuron-telemetry capture harness for qwen36.
#
# Plan: docs/research/qwen36-neurons-harness.md
# Drives an already-running capture serve (scratch port) one corpus prompt at a time,
# streaming with reasoning enabled, and writes one directory per session:
#
#   <runs>/<run-id>/<NN-category__slug>/
#     session.jsonl   the engine's compact fingerprint (moved from TENSORFOLD_NEURON_PATH)
#     reply.txt       detokenized visible reply: reasoning_content then content
#     events.json     judge labels; starts as [] and is filled in after the run
#     taps/           empty; reserved for full hidden-state captures
#     stream.sse      raw SSE response, kept for forensics (not part of the plan's four files)
#
# Session.jsonl coordination: the engine opens ONE sink path (TENSORFOLD_NEURON_PATH,
# default ./neuron.jsonl) at serve start and, at each session's end, publishes the whole
# file by renaming a temp over that path. The harness therefore MOVES that file into the
# finished session's directory; the engine recreates the path on the next session. A file
# already present when the harness starts is moved aside to <run>/preexisting-session.jsonl.
#
# Dependency-light: bash + coreutils + curl + python3 (stdlib only; jq is not required).
set -uo pipefail
export LC_ALL=C

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)

CORPUS_DIR=${TENSORFOLD_NEURON_CORPUS:-$REPO_DIR/tools/neuron_corpus}
# Capture data is large and not meant for the repo: default outside the work tree.
RUNS_ROOT=${TENSORFOLD_NEURON_RUNS:-${XDG_DATA_HOME:-$HOME/.local/share}/tensorfold/neuron-runs}
URL=${TENSORFOLD_NEURON_URL:-http://127.0.0.1:8006}
URL=${URL%/}
MODEL=${TENSORFOLD_NEURON_MODEL:-tensorfold}
ENGINE_PATH=${TENSORFOLD_NEURON_PATH:-}
SERVE_BIN=${TENSORFOLD_SERVE_BIN:-$REPO_DIR/zig-out/bin/tensorfold}
EFFORT=${TENSORFOLD_NEURON_EFFORT:-high}
API_KEY=${TENSORFOLD_NEURON_API_KEY:-}
CAP_GB=${TENSORFOLD_NEURON_DISK_GB:-5}
MAX_TOKENS=${TENSORFOLD_NEURON_MAX_TOKENS:-1024}
TIMEOUT=${TENSORFOLD_NEURON_TIMEOUT:-900}

DRY=0
LIMIT=0
RUN_DIR=
SESSION_CURRENT=

usage() {
  cat <<'EOF'
usage: neuron_capture.sh [options]

  --url URL            capture-serve base URL            (env TENSORFOLD_NEURON_URL, default http://127.0.0.1:8006)
  --model NAME         model id sent in requests         (env TENSORFOLD_NEURON_MODEL, default "tensorfold")
  --engine-path PATH   where the engine writes its JSONL (env TENSORFOLD_NEURON_PATH; required for a real run)
  --runs DIR           runs root; a <UTC-timestamp> run dir is made under it
                       (env TENSORFOLD_NEURON_RUNS, default ${XDG_DATA_HOME:-~/.local/share}/tensorfold/neuron-runs)
  --run-dir DIR        use DIR as this run's directory instead of <runs>/<ts>
  --corpus DIR         prompt corpus                     (env TENSORFOLD_NEURON_CORPUS, default tools/neuron_corpus)
  --serve-bin PATH     binary to verify                  (env TENSORFOLD_SERVE_BIN, default zig-out/bin/tensorfold)
  --disk-cap-gb N      cap on the whole runs root, GB    (env TENSORFOLD_NEURON_DISK_GB, default 5)
  --max-tokens N       reply limit per request           (default 1024)
  --effort LEVEL       reasoning effort: minimal..max    (default high)
  --timeout S          per-request curl timeout          (default 900)
  --limit N            capture only the first N prompts
  --dry-run            parse the corpus, print the run plan, contact nothing
  -h, --help           this text
EOF
}

die() { printf 'error: %s\n' "$*" >&2; exit 1; }
note() { printf '%s\n' "$*"; }

while [ $# -gt 0 ]; do
  case $1 in
    --url) URL=${2%/}; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --engine-path) ENGINE_PATH=$2; shift 2 ;;
    --runs) RUNS_ROOT=$2; shift 2 ;;
    --run-dir) RUN_DIR=$2; shift 2 ;;
    --corpus) CORPUS_DIR=$2; shift 2 ;;
    --serve-bin) SERVE_BIN=$2; shift 2 ;;
    --disk-cap-gb) CAP_GB=$2; shift 2 ;;
    --max-tokens) MAX_TOKENS=$2; shift 2 ;;
    --effort) EFFORT=$2; shift 2 ;;
    --timeout) TIMEOUT=$2; shift 2 ;;
    --limit) LIMIT=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1 (try --help)" ;;
  esac
done

command -v curl >/dev/null 2>&1 || die "curl not found"
command -v python3 >/dev/null 2>&1 || die "python3 not found"

# ---------------------------------------------------------------- corpus parse
[ -d "$CORPUS_DIR" ] || die "corpus directory not found: $CORPUS_DIR"

CATEGORIES=" reasoning-puzzle multi-step-math code-debug adversarial sudden-insight keyword-rich "
prompts=(); ids=(); cats=(); kws=(); orders=()

shopt -s nullglob
for f in "$CORPUS_DIR"/*.txt; do
  base=${f##*/}; base=${base%.txt}
  if ! [[ $base =~ ^([0-9]+)-([a-z][a-z-]*)__(.+)$ ]]; then
    die "corpus file does not match <NN>-<category>__<slug>.txt: ${f##*/}"
  fi
  order=${BASH_REMATCH[1]}; cat_full=${BASH_REMATCH[2]}; slug=${BASH_REMATCH[3]}
  cat=$cat_full; kw=
  case $cat_full in
    keyword-rich-*) cat=keyword-rich; kw=${cat_full#keyword-rich-} ;;
  esac
  case $CATEGORIES in
    *" $cat "*) ;;
    *) die "unknown category '$cat' in ${f##*/} (allowed:${CATEGORIES% })" ;;
  esac
  prompts+=("$f"); ids+=("$base"); cats+=("$cat"); kws+=("$kw"); orders+=("$order")
done
shopt -u nullglob
[ ${#prompts[@]} -gt 0 ] || die "no .txt prompts in $CORPUS_DIR"
[ "$LIMIT" -gt 0 ] && [ "$LIMIT" -lt ${#prompts[@]} ] && {
  prompts=("${prompts[@]:0:$LIMIT}"); ids=("${ids[@]:0:$LIMIT}"); cats=("${cats[@]:0:$LIMIT}")
  kws=("${kws[@]:0:$LIMIT}"); orders=("${orders[@]:0:$LIMIT}")
}

# duplicate order numbers would make run order ambiguous
dups=$(printf '%s\n' "${orders[@]}" | sort | uniq -d)
[ -z "$dups" ] || die "duplicate numeric order prefix: $(echo "$dups" | tr '\n' ' ')"

# sorted glob is already LC_ALL=C sorted by name, which is the documented run order;
# verify the numeric prefixes ascend so a misnamed file cannot reorder silently.
prev=0
for o in "${orders[@]}"; do
  if [ $((10#$o)) -lt "$prev" ]; then die "corpus not sorted by numeric prefix at order $o"; fi
  prev=$((10#$o))
done

# ---------------------------------------------------------------- helpers
now_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
dir_kb() { du -sk -- "$1" 2>/dev/null | cut -f1; }
runs_kb() { du -sk -- "$RUNS_ROOT" 2>/dev/null | cut -f1; }
cap_kb() {
  awk -v g="$CAP_GB" 'BEGIN { printf "%d\n", g * 1024 * 1024 }'
}

# JSON string for the few controlled values that reach the manifest.
jstr() {
  python3 -c 'import json,sys; print(json.dumps(sys.argv[-1]))' -- "$1"
}

make_body() { # $1 = prompt file, $2 = destination json
  python3 - "$1" "$2" "$MODEL" "$EFFORT" "$MAX_TOKENS" <<'PY'
import json, sys
src, dst, model, effort, max_tokens = sys.argv[1:6]
prompt = open(src, encoding="utf-8").read()
body = {
    "model": model,
    "stream": True,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": int(max_tokens),
    "chat_template_kwargs": {"enable_thinking": True},
    "reasoning_effort": effort,
}
open(dst, "w", encoding="utf-8").write(json.dumps(body))
PY
}

detokenize() { # $1 = stream.sse, $2 = reply.txt ; echoes a one-line summary
  python3 - "$1" "$2" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
reason, content, finish, err = [], [], None, None
with open(src, encoding="utf-8", errors="replace") as fh:
    for line in fh:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk, dict) and "error" in chunk:
            err = chunk["error"]
            break
        for ch in (chunk.get("choices") or []) if isinstance(chunk, dict) else []:
            d = ch.get("delta") or ch.get("message") or {}
            r, c = d.get("reasoning_content") or d.get("reasoning"), d.get("content")
            if isinstance(r, str) and r:
                reason.append(r)
            if isinstance(c, str) and c:
                content.append(c)
            elif isinstance(c, list):  # content parts
                for p in c:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        content.append(p["text"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
text = "".join(reason)
if text and not text.endswith("\n"):
    text += "\n"
text += "".join(content)
with open(dst, "w", encoding="utf-8") as out:
    out.write(text)
summary = "reasoning_chars=%d content_chars=%d finish=%s" % (
    sum(map(len, reason)), sum(map(len, content)), finish or "-")
if err is not None:
    print("sse_error=%s %s" % (json.dumps(err)[:200], summary))
    sys.exit(3)
print(summary)
PY
}

prune_to_cap() {
  local cap cur d kb
  cap=$(cap_kb)
  cur=$(runs_kb); cur=${cur:-0}
  [ "$cur" -le "$cap" ] && return 0
  note "[disk] $cur KB in $RUNS_ROOT over cap $cap KB (${CAP_GB} GB) — pruning oldest complete sessions"
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    [ "$d" = "${SESSION_CURRENT:-}" ] && continue
    [ -f "$d/session.jsonl" ] && [ -f "$d/reply.txt" ] || continue
    kb=$(dir_kb "$d"); kb=${kb:-0}
    rm -rf -- "$d"
    note "[disk] pruned $d (${kb} KB) — now $(runs_kb) KB"
    cur=$(runs_kb); cur=${cur:-0}
    [ "$cur" -le "$cap" ] && return 0
  done < <(find "$RUNS_ROOT" -mindepth 2 -maxdepth 2 -type d -printf '%T@ %p\n' 2>/dev/null | sort -n | cut -d' ' -f2-)
  cur=$(runs_kb); cur=${cur:-0}
  [ "$cur" -le "$cap" ] || note "[disk] WARN: still at $cur KB after pruning (only incomplete sessions left)"
}

# ---------------------------------------------------------------- dry run
if [ "$DRY" -eq 1 ]; then
  if [ -n "$RUN_DIR" ]; then run_shown=$RUN_DIR; else run_shown="$RUNS_ROOT/$(date -u +%Y%m%dT%H%M%SZ)"; fi
  note "[corpus]   $CORPUS_DIR"
  note "[out]      $run_shown"
  if [ -x "$SERVE_BIN" ]; then
    note "[serve]    $SERVE_BIN (exists, executable)"
  else
    note "[serve]    $SERVE_BIN (MISSING or not executable — a real run would stop here)"
  fi
  note "[endpoint] GET $URL/health — skipped (dry-run, no network)"
  if [ -n "$ENGINE_PATH" ]; then
    note "[engine]   TENSORFOLD_NEURON_PATH=$ENGINE_PATH (moved into each session dir)"
  else
    note "[engine]   TENSORFOLD_NEURON_PATH unset — a real run would stop here; session.jsonl needs it"
  fi
  note ""
  printf '%-5s %-16s %-22s %-46s %6s\n' ORDER CATEGORY KEYWORD PROMPT BYTES
  total_bytes=0
  for i in "${!prompts[@]}"; do
    b=$(wc -c < "${prompts[$i]}" | tr -d ' ')
    total_bytes=$((total_bytes + b))
    kw=${kws[$i]:--}
    printf '%-5s %-16s %-22s %-46s %6s\n' "${orders[$i]}" "${cats[$i]}" "$kw" "${ids[$i]}.txt" "$b"
  done
  n_kw=0; for k in "${kws[@]}"; do [ -n "$k" ] && n_kw=$((n_kw + 1)); done
  note ""
  note "[totals]   prompts=${#prompts[@]} categories=$(printf '%s\n' "${cats[@]}" | sort -u | wc -l | tr -d ' ') keyword_prompts=$n_kw corpus_bytes=$total_bytes disk_cap_gb=$CAP_GB"
  note "[layout]   <out>/<NN-category__slug>/{session.jsonl,reply.txt,events.json,taps/} + stream.sse"
  note "[dry-run]  would POST ${#prompts[@]} streaming chat requests to $URL/v1/chat/completions (model '$MODEL', reasoning effort '$EFFORT', max_tokens $MAX_TOKENS)"
  note "[dry-run]  endpoint check skipped; engine not contacted"
  note "[dry-run]  OK"
  exit 0
fi

# ---------------------------------------------------------------- preflight (real run)
[ -x "$SERVE_BIN" ] || die "serve binary not executable: $SERVE_BIN (set --serve-bin)"
[ -n "$ENGINE_PATH" ] || die "--engine-path / TENSORFOLD_NEURON_PATH is required for a real run"
[ -w "$(dirname -- "$ENGINE_PATH")" ] || die "engine path directory is not writable: $(dirname -- "$ENGINE_PATH")"

auth_hdr=()
[ -n "$API_KEY" ] && auth_hdr=(-H "Authorization: Bearer $API_KEY")

health=$(curl -sS -m 5 -o /dev/null -w '%{http_code}' "$URL/health" 2>/dev/null) ||
  die "endpoint unreachable: $URL/health"
[ "$health" = "200" ] || die "endpoint $URL/health returned HTTP ${health:-none} (is the capture serve up on the scratch port?)"
note "[check] $URL/health 200; binary $SERVE_BIN"

mkdir -p -- "$RUNS_ROOT"
if [ -z "$RUN_DIR" ]; then
  RUN_DIR="$RUNS_ROOT/$(date -u +%Y%m%dT%H%M%SZ)"
fi
mkdir -p -- "$RUN_DIR"
note "[run]   $RUN_DIR"

if [ -f "$ENGINE_PATH" ]; then
  mv -- "$ENGINE_PATH" "$RUN_DIR/preexisting-session.jsonl" &&
    note "[engine] moved a pre-existing $ENGINE_PATH aside to $RUN_DIR/preexisting-session.jsonl"
fi

run_started=$(now_utc)
note "[start] $run_started  prompts=${#prompts[@]}  cap=${CAP_GB}GB"
status_all=0

for i in "${!prompts[@]}"; do
  name=${ids[$i]}
  SESSION_CURRENT="$RUN_DIR/$name"
  session=$SESSION_CURRENT
  mkdir -p -- "$session/taps"
  printf '[]\n' > "$session/events.json"

  prune_to_cap

  make_body "${prompts[$i]}" "$session/request.json" || { note "[fail] could not build request for $name"; status_all=1; continue; }

  before=""
  [ -f "$ENGINE_PATH" ] && before=$(stat -c '%s:%Y' -- "$ENGINE_PATH" 2>/dev/null)

  started=$(date +%s)
  code=$(curl -sS -N --max-time "$TIMEOUT" \
      -H 'Content-Type: application/json' ${auth_hdr[@]+"${auth_hdr[@]}"} \
      --data-binary @"$session/request.json" \
      -o "$session/stream.sse" -w '%{http_code}' \
      "$URL/v1/chat/completions" 2>"$session/curl.err")
  rc=$?
  seconds=$(( $(date +%s) - started ))
  rm -f -- "$session/request.json"
  [ -s "$session/curl.err" ] || rm -f -- "$session/curl.err"

  status=ok; finish=-; summary=
  if [ "$rc" -ne 0 ] || [ "$code" != "200" ]; then
    status="http_${code}_curl_${rc}"; status_all=1
    note "[fail] $name http=$code curl=$rc ($(head -c 200 "$session/curl.err" 2>/dev/null | tr '\n' ' '))"
  else
    summary=$(detokenize "$session/stream.sse" "$session/reply.txt") || { status="sse_parse"; status_all=1; }
    finish=$(printf '%s' "$summary" | sed -n 's/.*finish=\([^ ]*\).*/\1/p')
    note "[ok]   $name  ${seconds}s  $summary"
  fi

  # Move the engine's published session file in. The sink renames a fresh temp over
  # TENSORFOLD_NEURON_PATH at each session end, so an absent path afterwards is expected.
  lines=0
  if [ -n "$ENGINE_PATH" ]; then
    got=0
    for _ in $(seq 1 40); do
      if [ -f "$ENGINE_PATH" ]; then
        cur=$(stat -c '%s:%Y' -- "$ENGINE_PATH" 2>/dev/null)
        if [ "$cur" != "$before" ]; then
          mv -- "$ENGINE_PATH" "$session/session.jsonl" && got=1
          break
        fi
      fi
      sleep 0.25
    done
    if [ "$got" -eq 1 ]; then
      lines=$(wc -l < "$session/session.jsonl" | tr -d ' ')
      note "       session.jsonl ${lines} lines"
    else
      [ "$status" = ok ] && status="no_engine_file"
      note "       WARN: $ENGINE_PATH did not change within 10s — session.jsonl missing"
      status_all=1
    fi
  fi

  printf '{"order":%s,"prompt_id":%s,"category":%s,"keyword":%s,"prompt_file":%s,"session":%s,"http_code":%s,"finish":%s,"lines":%s,"seconds":%s,"status":%s}\n' \
    "$((10#${orders[$i]}))" \
    "$(jstr "$name")" "$(jstr "${cats[$i]}")" \
    "$([ -n "${kws[$i]}" ] && jstr "${kws[$i]}" || echo null)" \
    "$(jstr "${prompts[$i]}")" "$(jstr "$name")" \
    "${code:-0}" "$(jstr "$finish")" "$lines" "$seconds" "$(jstr "$status")" \
    >> "$RUN_DIR/manifest.jsonl"
done

note "[done] $(now_utc)  run=$RUN_DIR  manifest=$RUN_DIR/manifest.jsonl"
if [ "$status_all" -ne 0 ]; then
  note "[done] finished with failures — see status fields in manifest.jsonl"
fi
note "[next] judge: fill events.json in each session dir, then run: python3 $REPO_DIR/tools/neuron_extract.py \"$RUN_DIR\""
exit "$status_all"
