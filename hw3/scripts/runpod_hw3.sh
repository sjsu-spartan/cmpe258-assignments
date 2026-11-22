#!/usr/bin/env bash
# Trigger, monitor, guard, backup, and fetch CMPE 258 HW3 runs on a Runpod GPU Pod over SSH.
#
# Usage:
#   ./runpod_hw3.sh sync    --ssh "root@<ip>" --port <port> [--key ~/.ssh/id_ed25519]
#   ./runpod_hw3.sh setup   --ssh "root@<ip>" --port <port> [--key ~/.ssh/id_ed25519]
#   ./runpod_hw3.sh dry-run --ssh "root@<ip>" --port <port> [--dtype fp32|bf16]
#   ./runpod_hw3.sh smoke   --ssh "root@<ip>" --port <port>
#   ./runpod_hw3.sh run     --ssh "root@<ip>" --port <port> [--dtype fp32|bf16] [--only "bpb bench"] \
#                           [--auto-stop|--no-auto-stop] [--stop-grace 600] [--max-hours 12]
#   ./runpod_hw3.sh status  --ssh "root@<ip>" --port <port>
#   ./runpod_hw3.sh backup  --ssh "root@<ip>" --port <port> [--dest <local_dir>]
#   ./runpod_hw3.sh fetch   --ssh "root@<ip>" --port <port> [--dest <local_dir>]
#   ./runpod_hw3.sh all     --ssh "root@<ip>" --port <port> [--dtype fp32|bf16] [--stop-grace 600] [--max-hours 12]
#
# Crash & cost guards built into `run` (enabled by default):
#   - Detached via `setsid` so SSH disconnects never send SIGHUP.
#   - Resumable per job (`DONE` markers on persistent `/workspace`).
#   - Hard wall-clock deadline (`--max-hours 12`) stops runaway hangs.
#   - Auto-stops (never terminates) the Pod on completion OR error after `--stop-grace` seconds
#     (default 600s) using the Pod's own `runpodctl` + PID 1 Runpod env, preserving `/workspace`
#     while stopping GPU billing immediately. Create `/workspace/hw3_run/CANCEL_AUTOSTOP` to abort stop.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HW3_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ASSIGN_DIR="$(cd "$HW3_DIR/.." && pwd)"
REPO_ROOT="$(git -C "$HW3_DIR" rev-parse --show-toplevel 2>/dev/null || true)"

CMD="${1:-}"
if [[ -z "$CMD" || "$CMD" == "-h" || "$CMD" == "--help" ]]; then
  sed -n '2,23p' "$0"
  exit 0
fi
shift

SSH_HOST="${RUNPOD_SSH_HOST:-}"
SSH_PORT="${RUNPOD_SSH_PORT:-22}"
SSH_KEY="${RUNPOD_SSH_KEY:-}"
REMOTE_DIR="${RUNPOD_REMOTE_DIR:-/workspace/hw3_run}"
DEVICE="cuda"
DTYPE="fp32"
ONLY_STAGES=""
FETCH_DEST="$HW3_DIR"
AUTO_STOP="1"
STOP_GRACE="600"
MAX_HOURS="12"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh) SSH_HOST="$2"; shift 2 ;;
    --port) SSH_PORT="$2"; shift 2 ;;
    --key) SSH_KEY="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --only) ONLY_STAGES="$2"; shift 2 ;;
    --dest) FETCH_DEST="$2"; shift 2 ;;
    --auto-stop) AUTO_STOP="1"; shift ;;
    --no-auto-stop) AUTO_STOP="0"; shift ;;
    --stop-grace) STOP_GRACE="$2"; shift 2 ;;
    --max-hours) MAX_HOURS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$SSH_HOST" ]]; then
  echo "Error: pass --ssh root@<ip> (or set RUNPOD_SSH_HOST)." >&2
  exit 2
fi

SSH_OPTS=(-p "$SSH_PORT" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
if [[ -n "$SSH_KEY" ]]; then
  SSH_OPTS+=(-i "$SSH_KEY")
fi

RSYNC_SSH="ssh -p $SSH_PORT -o StrictHostKeyChecking=accept-new"
if [[ -n "$SSH_KEY" ]]; then
  RSYNC_SSH="$RSYNC_SSH -i $SSH_KEY"
fi

remote() {
  ssh "${SSH_OPTS[@]}" "$SSH_HOST" "$@"
}

git_commit() {
  if [[ -n "$REPO_ROOT" ]]; then
    git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo ""
  else
    echo ""
  fi
}

do_sync() {
  local commit
  commit="$(git_commit)"
  echo "[runpod] syncing hw3/ and nanolm_course/ -> ${SSH_HOST}:${REMOTE_DIR}"
  remote "mkdir -p '${REMOTE_DIR}/hw3' '${REMOTE_DIR}/nanolm_course' /workspace/hf_cache"
  rsync -rlptz --no-owner --no-group --delete \
    --exclude '.venv/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '.DS_Store' \
    --exclude 'results/raw/' \
    -e "$RSYNC_SSH" \
    "${ASSIGN_DIR}/hw3/" "${SSH_HOST}:${REMOTE_DIR}/hw3/"
  rsync -rlptz --no-owner --no-group --delete \
    --exclude '.venv/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '.DS_Store' \
    --exclude 'outputs/' \
    --exclude 'data/' \
    -e "$RSYNC_SSH" \
    "${ASSIGN_DIR}/nanolm_course/" "${SSH_HOST}:${REMOTE_DIR}/nanolm_course/"
  if [[ -n "$commit" ]]; then
    remote "printf '%s\n' '${commit}' > '${REMOTE_DIR}/.git_commit'"
  fi
  echo "[runpod] sync complete (commit=${commit:-unknown})"
}

do_setup() {
  echo "[runpod] checking GPU, installing HW3 Python dependencies, running tests, and preparing FineWeb shard"
  remote "bash -lc '
    set -euo pipefail
    export HF_HOME=/workspace/hf_cache
    python3 -c \"import torch; print(\\\"torch\\\", torch.__version__, \\\"cuda\\\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \\\"none\\\")\"
    command -v runpodctl >/dev/null && echo \"runpodctl present: \$(runpodctl version 2>&1 || true)\" || echo \"warning: runpodctl not found on pod\"
    python3 -m pip install -q --break-system-packages \
      transformers peft lm-eval datasets accelerate scipy \
      numpy pyyaml sentencepiece tiktoken pandas matplotlib \
      huggingface_hub pytest tabulate langdetect immutabledict
    python3 -c \"import torch, transformers, peft, lm_eval, datasets, accelerate, scipy; print(\\\"versions:\\\", torch.__version__, transformers.__version__, peft.__version__, lm_eval.__version__, datasets.__version__)\"
    cd \"${REMOTE_DIR}/nanolm_course\"
    python3 -m pytest nanolm/tests -q
    python3 -m nanolm.prepare --golf-shards 1 --dest data/golf
  '"
}

do_dry_run() {
  local only_arg=""
  if [[ -n "$ONLY_STAGES" ]]; then
    only_arg="--only ${ONLY_STAGES}"
  fi
  echo "[runpod] running HW3 preflight + dry-run (device=${DEVICE}, dtype=${DTYPE})"
  remote "bash -lc '
    set -euo pipefail
    export HF_HOME=/workspace/hf_cache
    cd \"${REMOTE_DIR}\"
    python3 hw3/scripts/run_hw3.py --device \"${DEVICE}\" --dtype \"${DTYPE}\" ${only_arg} --dry-run
  '"
}

do_smoke() {
  echo "[runpod] running HW3 smoke test (CPU tiny random models)"
  remote "bash -lc '
    set -euo pipefail
    export HF_HOME=/workspace/hf_cache
    cd \"${REMOTE_DIR}\"
    python3 hw3/scripts/run_hw3.py --smoke
  '"
}

do_run() {
  local only_arg=""
  if [[ -n "$ONLY_STAGES" ]]; then
    only_arg="--only ${ONLY_STAGES}"
  fi
  echo "[runpod] launching HW3 suite detached on Pod (device=${DEVICE}, dtype=${DTYPE}, auto_stop=${AUTO_STOP}, stop_grace=${STOP_GRACE}s, max_hours=${MAX_HOURS}h)"
  remote "bash -lc '
    set -euo pipefail
    cat > \"${REMOTE_DIR}/run_wrapper.sh\" <<'\''WRAPPER_EOF'\''
#!/usr/bin/env bash
set -u
REMOTE_DIR=\"\$1\"
DEVICE=\"\$2\"
DTYPE=\"\$3\"
AUTO_STOP=\"\$4\"
STOP_GRACE=\"\$5\"
MAX_HOURS=\"\$6\"
shift 6

export HF_HOME=/workspace/hf_cache
cd \"\$REMOTE_DIR\"

# Import RUNPOD_POD_ID and pod-scoped RUNPOD_API_KEY from PID 1 without printing them.
if [[ -r /proc/1/environ ]]; then
  while IFS= read -r -d \"\" kv; do
    case \"\$kv\" in
      RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export \"\$kv\" ;;
    esac
  done < /proc/1/environ
fi

rm -f \"\$REMOTE_DIR/hw3_run.exit\" \"\$REMOTE_DIR/CANCEL_AUTOSTOP\"
printf \"RUNNING started=%s pod=%s\n\" \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" \"\${RUNPOD_POD_ID:-unknown}\" > \"\$REMOTE_DIR/hw3_run.status\"

set +e
if command -v timeout >/dev/null 2>&1 && [[ \"\$MAX_HOURS\" -gt 0 ]]; then
  timeout --signal=TERM --kill-after=60s \"\${MAX_HOURS}h\" python3 hw3/scripts/run_hw3.py --device \"\$DEVICE\" --dtype \"\$DTYPE\" \"\$@\"
  RC=\$?
else
  python3 hw3/scripts/run_hw3.py --device \"\$DEVICE\" --dtype \"\$DTYPE\" \"\$@\"
  RC=\$?
fi
set -e

echo \"\$RC\" > \"\$REMOTE_DIR/hw3_run.exit\"
if [[ \"\$RC\" -eq 0 ]]; then
  STATE=\"COMPLETED\"
elif [[ \"\$RC\" -eq 124 ]]; then
  STATE=\"TIMED_OUT\"
else
  STATE=\"FAILED\"
fi
printf \"%s rc=%s finished=%s pod=%s\n\" \"\$STATE\" \"\$RC\" \"\$(date -u +%Y-%m-%dT%H:%M:%SZ)\" \"\${RUNPOD_POD_ID:-unknown}\" > \"\$REMOTE_DIR/hw3_run.status\"
echo \"[wrapper] \$STATE (rc=\$RC) at \$(date -u +%Y-%m-%dT%H:%M:%SZ)\"
sync || true

if [[ \"\$AUTO_STOP\" == \"1\" ]]; then
  echo \"[wrapper] auto-stop armed: waiting \${STOP_GRACE}s grace period (touch \$REMOTE_DIR/CANCEL_AUTOSTOP to cancel)\"
  sleep \"\$STOP_GRACE\"
  if [[ -f \"\$REMOTE_DIR/CANCEL_AUTOSTOP\" ]]; then
    echo \"[wrapper] CANCEL_AUTOSTOP present; leaving Pod running.\"
  elif [[ -n \"\${RUNPOD_POD_ID:-}\" ]] && command -v runpodctl >/dev/null 2>&1; then
    echo \"[wrapper] stopping Pod \$RUNPOD_POD_ID to halt GPU billing (persistent /workspace preserved)\"
    runpodctl stop pod \"\$RUNPOD_POD_ID\" || runpodctl pod stop \"\$RUNPOD_POD_ID\" || echo \"[wrapper] warning: runpodctl stop failed; stop via MCP/console\"
  else
    echo \"[wrapper] warning: RUNPOD_POD_ID or runpodctl unavailable; cannot self-stop.\"
  fi
fi
exit \"\$RC\"
WRAPPER_EOF
    chmod +x \"${REMOTE_DIR}/run_wrapper.sh\"
    setsid \"${REMOTE_DIR}/run_wrapper.sh\" \"${REMOTE_DIR}\" \"${DEVICE}\" \"${DTYPE}\" \"${AUTO_STOP}\" \"${STOP_GRACE}\" \"${MAX_HOURS}\" ${only_arg} \
      > \"${REMOTE_DIR}/hw3_run.log\" 2>&1 < /dev/null &
    PID=\$!
    echo \"\$PID\" > \"${REMOTE_DIR}/hw3_run.pid\"
    echo \"[runpod] started wrapper pid=\$PID | log=${REMOTE_DIR}/hw3_run.log\"
  '"
  echo "[runpod] monitor with: $0 status --ssh ${SSH_HOST} --port ${SSH_PORT}"
}

do_status() {
  remote "bash -lc '
    set -euo pipefail
    export HF_HOME=/workspace/hf_cache
    cd \"${REMOTE_DIR}\"
    [[ -f hw3_run.status ]] && echo \"[status] \$(cat hw3_run.status)\" || echo \"[status] no status file\"
    [[ -f hw3_run.exit ]] && echo \"[exit] rc=\$(cat hw3_run.exit)\" || true
    if [[ -f hw3_run.pid ]]; then
      PID=\$(cat hw3_run.pid)
      if kill -0 \"\$PID\" 2>/dev/null; then
        echo \"[wrapper] RUNNING (pid=\$PID)\"
      else
        echo \"[wrapper] EXITED (pid=\$PID)\"
      fi
    else
      echo \"[wrapper] no pid file\"
    fi
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    df -h /workspace | tail -n 1
    echo \"--- monitor.py ---\"
    python3 hw3/scripts/monitor.py || true
    echo \"--- tail hw3_run.log ---\"
    tail -n 25 hw3_run.log 2>/dev/null || true
  '"
}

do_backup() {
  local snap_dir="${FETCH_DEST}/backup_pod_snapshot"
  mkdir -p "${snap_dir}/results" "${snap_dir}/figures" "${snap_dir}/hw3_runs_meta"
  echo "[runpod] backing up incremental progress + metadata -> ${snap_dir}"
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3/results/" "${snap_dir}/results/" 2>/dev/null || true
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3/figures/" "${snap_dir}/figures/" 2>/dev/null || true
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3_run.log" "${snap_dir}/hw3_run.log" 2>/dev/null || true
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3_run.status" "${snap_dir}/hw3_run.status" 2>/dev/null || true
  rsync -rlptz --no-owner --no-group --include '*/' --include 'DONE' --include 'env.json' --include 'metrics.json' --include 'config.yaml' --include 'results_*.json' --include 'bpb_docs.json' --include 'score_arc.json' --include 'per_example.json' --include 'probe_summary.json' --exclude '*' -e "$RSYNC_SSH" \
    "${SSH_HOST}:${REMOTE_DIR}/nanolm_course/outputs/hw3_runs/" "${snap_dir}/hw3_runs_meta/" 2>/dev/null || true
  echo "[runpod] backup snapshot complete -> ${snap_dir}"
}

do_fetch() {
  mkdir -p "${FETCH_DEST}/results" "${FETCH_DEST}/figures"
  echo "[runpod] fetching hw3 results/, figures/, and hw3_run.log -> ${FETCH_DEST}"
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3/results/" "${FETCH_DEST}/results/"
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3/figures/" "${FETCH_DEST}/figures/"
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3_run.log" "${FETCH_DEST}/hw3_run.log" 2>/dev/null || true
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw3_run.status" "${FETCH_DEST}/hw3_run.status" 2>/dev/null || true
  echo "[runpod] fetch complete -> ${FETCH_DEST}"
  echo "[runpod] remember to stop or terminate your Runpod Pod once results are verified."
}

case "$CMD" in
  sync) do_sync ;;
  setup) do_setup ;;
  dry-run) do_dry_run ;;
  smoke) do_smoke ;;
  run) do_run ;;
  status) do_status ;;
  backup) do_backup ;;
  fetch) do_fetch ;;
  all)
    do_sync
    do_setup
    do_dry_run
    do_run
    ;;
  *)
    echo "Unknown command: $CMD (expected: sync|setup|dry-run|smoke|run|status|backup|fetch|all)" >&2
    exit 2
    ;;
esac
