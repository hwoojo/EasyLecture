#!/usr/bin/env bash
# Runs on Jetson as the SSH user. Uses user services, no root deployment.
set -euo pipefail
umask 077
root="$HOME/easylecture-service"
config="$HOME/.config/easylecture"
action=${1:-status}
mkdir -p "$root/shared/data" "$root/shared/models" "$config"
exec 9>"$root/deploy.lock"
if [[ "$action" == activate || "$action" == rollback ]]; then
  flock -n 9 || { echo 'Another deployment is running.' >&2; exit 1; }
fi
if [[ "$action" == logs ]]; then
  units=(-u easylecture -u easylecture-ngrok)
  [[ -f "$HOME/.config/systemd/user/easylecture-cloudflared.service" ]] && units+=(-u easylecture-cloudflared)
  exec journalctl --user "${units[@]}" -n 80 -f
fi
if [[ "$action" == status ]]; then
  units=(easylecture easylecture-ngrok)
  [[ -f "$HOME/.config/systemd/user/easylecture-cloudflared.service" ]] && units+=(easylecture-cloudflared)
  systemctl --user is-active "${units[@]}" || true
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
required_commands=(ffmpeg ffprobe)
if [[ "$action" == activate ]]; then
  python_bin=${3:-python3.11}
  required_commands+=("$python_bin")
fi
missing=0
for required in "${required_commands[@]}"; do
  if ! command -v "$required" >/dev/null; then
    echo "Required executable not found: $required. Install it and retry deployment." >&2
    missing=1
  fi
done
(( missing == 0 )) || exit 1
"$ngrok_bin" config check --config "$config/ngrok.yml"
if [[ "$action" == activate ]]; then
  extras=${4:-ocr,stt}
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
previous=''
if [[ -e "$root/current" ]]; then
  previous=$(readlink -f "$root/current" || true)
fi
if systemctl --user is-active --quiet easylecture; then
  "$root/current/.venv/bin/python" "$root/current/deploy/probe.py" idle
fi
mkdir -p "$HOME/.config/systemd/user"
cp "$next/deploy/easylecture.service" "$HOME/.config/systemd/user/easylecture.service"
sed "s|/usr/local/bin/ngrok|$ngrok_bin|" "$next/deploy/easylecture-ngrok.service" > "$HOME/.config/systemd/user/easylecture-ngrok.service"
cloudflared_bin=$(command -v cloudflared || true)
if [[ -z "$cloudflared_bin" && -x "$HOME/.local/bin/cloudflared" ]]; then
  cloudflared_bin="$HOME/.local/bin/cloudflared"
fi
if [[ -n "$cloudflared_bin" && -f "$next/deploy/easylecture-cloudflared.service" ]]; then
  [[ "$cloudflared_bin" =~ ^[a-zA-Z0-9_./-]+$ ]] || exit 2
  sed "s|/usr/local/bin/cloudflared|$cloudflared_bin|" "$next/deploy/easylecture-cloudflared.service" > "$HOME/.config/systemd/user/easylecture-cloudflared.service"
fi
systemctl --user daemon-reload
# Shutdown waits for in-flight requests/jobs; the service does not forcibly kill them.
systemctl --user stop easylecture
ln -sfn "$next" "$root/current"
systemctl --user enable --now easylecture
if ! "$next/.venv/bin/python" "$next/deploy/probe.py" ready "$release"; then
  systemctl --user stop easylecture
  if [[ -n "$previous" && -x "$previous/.venv/bin/python" ]]; then
    ln -sfn "$previous" "$root/current"
    systemctl --user start easylecture
    echo "Restored previous release: $previous" >&2
  fi
  exit 1
fi
printf '%s %s\n' "$(date -u +%FT%TZ)" "$release" >> "$root/deployments.log"
systemctl --user enable --now easylecture-ngrok
systemctl --user restart easylecture-ngrok
if [[ -n "$cloudflared_bin" && -f "$HOME/.config/systemd/user/easylecture-cloudflared.service" ]]; then
  systemctl --user enable --now easylecture-cloudflared
fi
"$next/.venv/bin/python" "$next/deploy/probe.py" tunnel
