#!/usr/bin/env bash
# Stop hook: keeps the session working while checklist items remain,
# unless it is paused for Jimmy. Exit 2 blocks the stop and feeds stderr back to Claude.
set -u
cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/../..}" || exit 0
cat >/dev/null   # hook input on stdin is not needed

last=$(grep -v '^[[:space:]]*$' claude-progress.txt 2>/dev/null | grep -v '^#' | tail -n 1)
case "$last" in
  WAITING_FOR_JIMMY:*) exit 0 ;;
esac

if [ -f pyproject.toml ]; then
  if command -v uv >/dev/null 2>&1; then
    uv run pytest -q -x >/tmp/perturbstats-stop-tests.log 2>&1; rc=$?
  else
    python3 -m pytest -q -x >/tmp/perturbstats-stop-tests.log 2>&1; rc=$?
  fi
  # 0 = all passed, 5 = no tests collected yet
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 5 ]; then
    echo "Tests are failing, so you cannot stop yet. Fix them first. Last lines:" >&2
    tail -n 15 /tmp/perturbstats-stop-tests.log >&2
    exit 2
  fi
fi

next=$(python3 scripts/checklist_status.py 2>/dev/null | sed -n 's/^Next: //p')
if [ -n "$next" ]; then
  echo "The checklist is not finished. Next item: $next" >&2
  echo "Keep working. If this item truly needs Jimmy (Colab run, permission, or an undecided question), append one 'WAITING_FOR_JIMMY: ...' line to claude-progress.txt and stop." >&2
  exit 2
fi
exit 0
