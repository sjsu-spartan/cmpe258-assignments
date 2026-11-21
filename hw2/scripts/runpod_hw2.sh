#!/usr/bin/env bash
# Trigger, monitor, and fetch CMPE 258 HW2 runs on a Runpod GPU Pod over SSH.
#
# Usage:
#   ./runpod_hw2.sh sync        --ssh "root@<ip>" --port <port>
#   ./runpod_hw2.sh setup       --ssh "root@<ip>" --port <port>
#   ./runpod_hw2.sh smoke       --ssh "root@<ip>" --port <port> [--precision bf16|fp32]
#   ./runpod_hw2.sh replication --ssh "root@<ip>" --port <port> [--precision bf16|fp32]
#   ./runpod_hw2.sh run         --ssh "root@<ip>" --port <port> [--precision bf16|fp32] [--workers 1] [--gpus 0]
#   ./runpod_hw2.sh status      --ssh "root@<ip>" --port <port>
#   ./runpod_hw2.sh fetch       --ssh "root@<ip>" --port <port> [--dest <local_dir>]
#   ./runpod_hw2.sh all         --ssh "root@<ip>" --port <port> [--precision bf16|fp32] [--workers 1] [--gpus 0]
#
# Environment defaults:
#   RUNPOD_SSH_HOST   e.g. root@203.0.113.10
#   RUNPOD_SSH_PORT   e.g. 22123 (default: 22)
#   RUNPOD_SSH_KEY    optional path to SSH private key
#   RUNPOD_REMOTE_DIR remote working directory (default: /workspace/hw2_run)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HW2_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ASSIGN_DIR="$(cd "$HW2_DIR/.." && pwd)"
REPO_ROOT="$(git -C "$HW2_DIR" rev-parse --show-toplevel 2>/dev/null || true)"

CMD="${1:-}"
if [[ -z "$CMD" || "$CMD" == "-h" || "$CMD" == "--help" ]]; then
  sed -n '2,20p' "$0"
  exit 0
fi
shift

SSH_HOST="${RUNPOD_SSH_HOST:-}"
SSH_PORT="${RUNPOD_SSH_PORT:-22}"
SSH_KEY="${RUNPOD_SSH_KEY:-}"
REMOTE_DIR="${RUNPOD_REMOTE_DIR:-/workspace/hw2_run}"
DEVICE="cuda"
PRECISION="bf16"
WORKERS="1"
GPUS=""
FETCH_DEST="$HW2_DIR"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh) SSH_HOST="$2"; shift 2 ;;
    --port) SSH_PORT="$2"; shift 2 ;;
    --key) SSH_KEY="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --precision) PRECISION="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --dest) FETCH_DEST="$2"; shift 2 ;;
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
  echo "[runpod] syncing hw2/ and nanolm_course/ -> ${SSH_HOST}:${REMOTE_DIR}"
  remote "mkdir -p '${REMOTE_DIR}/hw2' '${REMOTE_DIR}/nanolm_course'"
  rsync -rlptz --no-owner --no-group --delete \
    --exclude '.venv/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '.DS_Store' \
    --exclude 'results/' \
    --exclude 'figures/' \
    -e "$RSYNC_SSH" \
    "${ASSIGN_DIR}/hw2/" "${SSH_HOST}:${REMOTE_DIR}/hw2/"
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
  echo "[runpod] checking GPU and installing Python dependencies on ${SSH_HOST}"
  remote "bash -lc '
    set -euo pipefail
    python3 -c \"import torch; print(\\\"torch\\\", torch.__version__, \\\"cuda\\\", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else \\\"none\\\")\"
    python3 -m pip install -q --break-system-packages pyyaml sentencepiece tiktoken pandas matplotlib scipy huggingface_hub datasets pytest tabulate
  '"
}

extra_gpu_flags() {
  if [[ -n "$GPUS" ]]; then
    printf -- "--gpus %s" "$GPUS"
  else
    printf -- "--workers %s" "$WORKERS"
  fi
}

do_smoke() {
  local gflags
  gflags="$(extra_gpu_flags)"
  echo "[runpod] running smoke test (device=${DEVICE}, precision=${PRECISION})"
  remote "bash -lc '
    set -euo pipefail
    cd \"${REMOTE_DIR}\"
    export HW2_GIT_COMMIT=\"\$(cat .git_commit 2>/dev/null || true)\"
    python3 hw2/scripts/run_hw2.py --smoke --device \"${DEVICE}\" --precision \"${PRECISION}\" ${gflags}
  '"
}

do_replication() {
  local gflags
  gflags="$(extra_gpu_flags)"
  echo "[runpod] running replication check hw2_t0_replication (device=${DEVICE}, precision=${PRECISION})"
  remote "bash -lc '
    set -euo pipefail
    cd \"${REMOTE_DIR}\"
    export HW2_GIT_COMMIT=\"\$(cat .git_commit 2>/dev/null || true)\"
    python3 hw2/scripts/run_hw2.py --only hw2_t0_replication --device \"${DEVICE}\" --precision \"${PRECISION}\" ${gflags}
  '"
}

do_run() {
  local gflags
  gflags="$(extra_gpu_flags)"
  echo "[runpod] launching full HW2 suite in background (device=${DEVICE}, precision=${PRECISION}, ${gflags})"
  remote "bash -lc '
    set -euo pipefail
    cd \"${REMOTE_DIR}\"
    export HW2_GIT_COMMIT=\"\$(cat .git_commit 2>/dev/null || true)\"
    nohup python3 hw2/scripts/run_hw2.py --device \"${DEVICE}\" --precision \"${PRECISION}\" ${gflags} \
      > \"${REMOTE_DIR}/runpod_hw2.log\" 2>&1 < /dev/null &
    PID=\$!
    echo \"\$PID\" > \"${REMOTE_DIR}/runpod_hw2.pid\"
    echo \"[runpod] started pid=\$PID | log=${REMOTE_DIR}/runpod_hw2.log\"
  '"
  echo "[runpod] monitor with: $0 status --ssh ${SSH_HOST} --port ${SSH_PORT}"
}

do_status() {
  remote "bash -lc '
    set -euo pipefail
    cd \"${REMOTE_DIR}\"
    if [[ -f runpod_hw2.pid ]]; then
      PID=\$(cat runpod_hw2.pid)
      if kill -0 \"\$PID\" 2>/dev/null; then
        echo \"[driver] RUNNING (pid=\$PID)\"
      else
        echo \"[driver] EXITED (pid=\$PID)\"
      fi
    else
      echo \"[driver] no pid file\"
    fi
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
    echo \"--- monitor.py ---\"
    python3 hw2/scripts/monitor.py || true
    echo \"--- tail runpod_hw2.log ---\"
    tail -n 20 runpod_hw2.log 2>/dev/null || true
  '"
}

do_fetch() {
  mkdir -p "${FETCH_DEST}/results" "${FETCH_DEST}/figures"
  echo "[runpod] fetching results/ and figures/ -> ${FETCH_DEST}"
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw2/results/" "${FETCH_DEST}/results/"
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/hw2/figures/" "${FETCH_DEST}/figures/"
  rsync -rlptz --no-owner --no-group -e "$RSYNC_SSH" "${SSH_HOST}:${REMOTE_DIR}/runpod_hw2.log" "${FETCH_DEST}/results/runpod_hw2.log" 2>/dev/null || true
  echo "[runpod] fetch complete -> ${FETCH_DEST}"
  echo "[runpod] remember to stop or terminate your Runpod Pod once results are verified."
}

case "$CMD" in
  sync) do_sync ;;
  setup) do_setup ;;
  smoke) do_smoke ;;
  replication) do_replication ;;
  run) do_run ;;
  status) do_status ;;
  fetch) do_fetch ;;
  all)
    do_sync
    do_setup
    do_smoke
    do_replication
    do_run
    ;;
  *)
    echo "Unknown command: $CMD (expected: sync|setup|smoke|replication|run|status|fetch|all)" >&2
    exit 2
    ;;
esac
