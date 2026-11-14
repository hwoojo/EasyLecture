#!/usr/bin/env bash
# Runs on Jetson as the SSH user. Uses user services, no root deployment.
set -euo pipefail
umask 077
root="$HOME/lecture2doc-service"
config="$HOME/.config/lecture2doc"
action=${1:-status}
mkdir -p "$root/shared/data" "$root/shared/models" "$config"
exec 9>"$root/deploy.lock"
if [[ "$action" == activate || "$action" == rollback ]]; then
  flock -n 9 || { echo 'Another deployment is running.' >&2; exit 1; }
fi
if [[ "$action" == logs ]]; then
  exec journalctl --user -u lecture2doc -u lecture2doc-ngrok -n 80 -f
fi
if [[ "$action" == status ]]; then
  systemctl --user is-active lecture2doc lecture2doc-ngrok || true
  echo 'Available releases:'
  ls -1 "$root/releases"
  exec "$root/current/.venv/bin/python" "$root/current/deploy/probe.py" status
fi
[[ "$action" == activate || "$action" == rollback ]] || exit 2
release=${2:-}
[[ "$release" =~ ^[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}$ ]] || exit 2
next="$root/releases/$release"
[[ -f "$next/deploy/remote.sh" ]] || { echo 'Release not found.' >&2; exit 1; }
if [[ "$HOME" == *' '* || "$HOME" == *'%'* ]]; then
  echo 'Demo installer requires a home directory without spaces or percent signs.' >&2
  exit 1
fi
systemctl --user show-environment >/dev/null
if [[ ! -f "$config/service.env" || ! -f "$config/ngrok.yml" ]]; then
  [[ -f "$config/service.env" ]] || cp "$next/deploy/service.env.example" "$config/service.env"
  [[ -f "$config/ngrok.yml" ]] || cp "$next/deploy/ngrok.yml.example" "$config/ngrok.yml"
  echo "Edit $config/service.env and $config/ngrok.yml, then run deploy again." >&2
  exit 1
fi
if rg_placeholder=$(sed -n '/your-demo\|YOUR_NGROK_AUTHTOKEN/p' "$config/service.env" "$config/ngrok.yml"); [[ -n "$rg_placeholder" ]]; then
  echo 'Fill in your ngrok domain and token in the configuration files.' >&2
  exit 1
fi
ngrok_bin=$(command -v ngrok) || { echo 'Install the ngrok ARM64 agent first.' >&2; exit 1; }
[[ "$ngrok_bin" =~ ^[a-zA-Z0-9_./-]+$ ]] || exit 2
"$ngrok_bin" config check --config "$config/ngrok.yml"
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
if [[ "$action" == activate ]]; then
  python_bin=${3:-python3.11}
  extras=${4:-ocr}
  "$python_bin" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
  "$python_bin" -m venv "$next/.venv"
  package="$next"
  [[ "$extras" == none ]] || package="$next[$extras]"
  "$next/.venv/bin/python" -m pip install -e "$package"
  "$next/.venv/bin/python" -m pip freeze > "$next/installed-packages.txt"
  "$next/.venv/bin/python" - "$next" "$release" "$5" "$6" <<'PY'
import datetime, json, pathlib, sys
root, release, commit, sha = sys.argv[1:]
metadata = dict(release=release, commit=commit, archive_sha256=sha,
                prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
pathlib.Path(root, 'deployment.json').write_text(json.dumps(metadata, indent=2) + '\n')
PY
fi
[[ -x "$next/.venv/bin/python" ]] || { echo 'Release environment missing.' >&2; exit 1; }
previous=$(readlink -f "$root/current" || true)
if systemctl --user is-active --quiet lecture2doc; then
  "$root/current/.venv/bin/python" "$root/current/deploy/probe.py" idle
fi
mkdir -p "$HOME/.config/systemd/user"
cp "$next/deploy/lecture2doc.service" "$HOME/.config/systemd/user/lecture2doc.service"
sed "s|/usr/local/bin/ngrok|$ngrok_bin|" "$next/deploy/lecture2doc-ngrok.service" > "$HOME/.config/systemd/user/lecture2doc-ngrok.service"
systemctl --user daemon-reload
# Shutdown waits for in-flight requests/jobs; the service does not forcibly kill them.
systemctl --user stop lecture2doc
ln -sfn "$next" "$root/current"
systemctl --user enable --now lecture2doc
if ! "$next/.venv/bin/python" "$next/deploy/probe.py" ready "$release"; then
  systemctl --user stop lecture2doc
  if [[ -n "$previous" && -x "$previous/.venv/bin/python" ]]; then
    ln -sfn "$previous" "$root/current"
    systemctl --user start lecture2doc
    echo "Restored previous release: $previous" >&2
  fi
  exit 1
fi
printf '%s %s\n' "$(date -u +%FT%TZ)" "$release" >> "$root/deployments.log"
systemctl --user enable --now lecture2doc-ngrok
systemctl --user restart lecture2doc-ngrok
"$next/.venv/bin/python" "$next/deploy/probe.py" tunnel
