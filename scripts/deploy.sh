#!/usr/bin/env bash
# Copy this checkout to every host in a tsched config, then restart the daemons.
#
#   scripts/deploy.sh [CONFIG]        CONFIG defaults to ~/.tsched/config.json
#
# Run it as the coordinator account, on the coordinator machine. For each host it copies
# the package to that host's "pythonpath" (the local host: a plain copy; the others: rsync
# over the host's "ssh" login). Hosts without "pythonpath" are skipped: install the package
# there yourself (pip install).
#
#   DEPLOY_SKIP_TESTS=1   do not run the tests first
#   DEPLOY_DRY_RUN=1      show what would be copied, copy nothing
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONFIG=${1:-${TSCHED_HOME:-$HOME/.tsched}/config.json}
PY=${TSCHED_PYTHON:-python3}
SHIP=(ml_task_scheduler tsched skills examples config.example.json README.md LICENSE)

[[ -f $CONFIG ]] || { echo "error: no config at $CONFIG" >&2; exit 1; }

if [[ -z ${DEPLOY_SKIP_TESTS:-} ]]; then
    echo "== tests"
    (cd "$ROOT" && "$PY" -m pytest -q)
fi

RSYNC=(rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude .venv)
[[ -n ${DEPLOY_DRY_RUN:-} ]] && RSYNC+=(--dry-run --itemize-changes)

# One line per host: name <TAB> ssh login (or "-" for the local host) <TAB> pythonpath (or "-")
hosts() {
    "$PY" - "$CONFIG" <<'PYEOF'
import json, sys
for h in json.load(open(sys.argv[1])).get("hosts", []):
    print(h["name"], h.get("ssh") or "-", h.get("pythonpath") or "-", sep="\t")
PYEOF
}

LOCAL_TARGET=
while IFS=$'\t' read -r name login target; do
    if [[ $target == - ]]; then
        echo "== $name: no pythonpath in the config, skipped"
        continue
    fi
    echo "== $name -> ${login/#-/local}:$target"
    sources=()
    for item in "${SHIP[@]}"; do sources+=("$ROOT/$item"); done
    if [[ $login == - ]]; then
        LOCAL_TARGET=$target
        if [[ $(cd "$target" 2>/dev/null && pwd -P) == $(cd "$ROOT" && pwd -P) ]]; then
            echo "   this checkout is the install directory, nothing to copy"
            continue
        fi
        mkdir -p "$target"
        "${RSYNC[@]}" "${sources[@]}" "$target/"
    else
        ssh -o BatchMode=yes "$login" "mkdir -p '$target'"
        "${RSYNC[@]}" "${sources[@]}" "$login:$target/"
    fi
done < <(hosts)

[[ -n ${DEPLOY_DRY_RUN:-} ]] && exit 0

TSCHED=${LOCAL_TARGET:-$ROOT}/tsched
echo "== restart"
"$TSCHED" admin restart
"$TSCHED" admin check
