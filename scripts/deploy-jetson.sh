#!/usr/bin/env bash
# Local entry point. SSH alias may point to a Tailscale IP or hostname.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
action=${1:-help}
target=${2:-${JETSON_HOST:-}}
if [[ "$action" == help || "$action" == --help ]]; then
  cat <<'HELP'
Usage: scripts/deploy-jetson.sh deploy|status|logs|rollback SSH_ALIAS [RELEASE]
  deploy    Upload the current committed code and restart the demo service.
  status    Show app/ngrok state, URL, release and jobs.
  logs      Follow app and ngrok logs (Ctrl+C to stop).
  rollback  Activate a previously deployed RELEASE (see status).
Optional: JETSON_HOST (SSH alias), JETSON_PYTHON (default python3.11),
          JETSON_EXTRAS (default ocr,stt; use none for the base app).
First run: see docs/JETSON_DEPLOY.md.
HELP
  exit 0
fi
[[ "$action" =~ ^(deploy|status|logs|rollback)$ ]] || { echo 'Unknown action' >&2; exit 2; }
[[ "$target" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]] || { echo 'Specify an SSH alias or user@host.' >&2; exit 2; }
if [[ "$action" == deploy ]]; then
  # Deployment identifies an exact commit; do not silently omit local changes.
  if [[ -n "$(git status --porcelain -- easylecture pyproject.toml deploy models scripts/deploy-jetson.sh)" ]]; then
    echo 'Commit application/deployment changes before deploying.' >&2
    exit 1
  fi
  commit=$(git rev-parse HEAD)
  release="$(date -u +%Y%m%dT%H%M%SZ)-${commit:0:12}"
  python_bin=${JETSON_PYTHON:-python3.11}
  extras=${JETSON_EXTRAS:-ocr,stt}
  [[ "$python_bin" =~ ^[a-zA-Z0-9_./-]+$ && "$extras" =~ ^(none|ocr|deep|stt|ocr,deep|ocr,stt|ocr,deep,stt|person|ocr,person|deep,person|stt,person|ocr,deep,person|ocr,stt,person|deep,stt,person|ocr,deep,stt,person)$ ]] || exit 2
  archive=$(mktemp)
  trap 'rm -f "$archive"' EXIT
  git archive --format=tar.gz HEAD easylecture pyproject.toml deploy models > "$archive"
  checksum=$(sha256sum "$archive" | cut -d' ' -f1)
  ssh "$target" "set -e; umask 077; mkdir -p easylecture-service/releases; mkdir easylecture-service/releases/$release; tar -xzf - -C easylecture-service/releases/$release" < "$archive"
  ssh "$target" "bash easylecture-service/releases/$release/deploy/remote.sh activate $release $python_bin $extras $commit $checksum"
elif [[ "$action" == rollback ]]; then
  release=${3:-}
  [[ "$release" =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}$ ]] || { echo 'Specify a release from status.' >&2; exit 2; }
  ssh "$target" "bash easylecture-service/current/deploy/remote.sh rollback $release"
else
  ssh "$target" "bash easylecture-service/current/deploy/remote.sh $action"
fi
