"""Deployment checks; secrets stay out of process arguments and output."""
import base64
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.request
import urllib.parse


def settings():
    result = {}
    path = Path.home() / '.config/easylecture/service.env'
    for line in path.read_text().splitlines():
        fields = shlex.split(line, comments=True)
        if not fields:
            continue
        if len(fields) != 1 or '=' not in fields[0]:
            raise ValueError('service.env: use KEY=value or KEY="value with spaces"')
        name, value = fields[0].split('=', 1)
        result[name] = value
    return result


def get(path, base='http://127.0.0.1:8765'):
    config = settings()
    headers = {'ngrok-skip-browser-warning': '1'}
    if config.get('EASYLECTURE_AUTH_PASSWORD'):
        pair = config.get('EASYLECTURE_AUTH_USER', '') + ':' + config['EASYLECTURE_AUTH_PASSWORD']
        headers['Authorization'] = 'Basic ' + base64.b64encode(pair.encode()).decode()
    request = urllib.request.Request(base + path, headers=headers)
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


def ngrok_url():
    try:
        # Inspector API is loopback-only. This is the actual active URL.
        with urllib.request.urlopen('http://127.0.0.1:4040/api/tunnels', timeout=3) as response:
            tunnels = json.load(response)['tunnels']
        allowed = [h.strip() for h in settings().get('EASYLECTURE_ALLOWED_HOSTS', '').split(',') if h.strip()]
        for tunnel in tunnels:
            url = tunnel['public_url']
            if url.startswith('https://') and urllib.parse.urlsplit(url).hostname in allowed:
                return url
    except (OSError, ValueError):
        pass
    return None


def cloudflared_url():
    try:
        with urllib.request.urlopen('http://127.0.0.1:20241/quicktunnel', timeout=2) as response:
            hostname = json.load(response).get('hostname', '').strip()
        if hostname.endswith('.trycloudflare.com'):
            return 'https://' + hostname
    except (OSError, ValueError):
        pass
    try:
        result = subprocess.run(
            ['journalctl', '--user', '-u', 'easylecture-cloudflared', '-n', '60', '--no-pager'],
            capture_output=True, text=True, timeout=3, check=False,
        )
        matches = re.findall(r'https://[a-z0-9-]+\.trycloudflare\.com', result.stdout)
        if matches:
            return matches[-1]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def verify_public_url(url, local):
    public = get('/api/app', base=url)
    if local.get('deployment') != public.get('deployment'):
        raise RuntimeError(f'Public URL {url} points to a different release')


def main():
    mode = sys.argv[1]
    if mode == 'idle':
        jobs = get('/api/jobs')
        active = [j['id'] for j in jobs if j['status'] in ('running', 'queued')]
        if active:
            raise RuntimeError('Processing/queued jobs; deploy after completion: ' + ', '.join(active))
    elif mode == 'ready':
        for _ in range(30):
            try:
                info = get('/api/app')
                if info.get('deployment', {}).get('release') == sys.argv[2]:
                    print(json.dumps(info, ensure_ascii=False, indent=2))
                    return
            except (OSError, ValueError):
                pass
            time.sleep(1)
        raise RuntimeError('App did not become ready with the expected release. Check service logs.')
    elif mode in ('tunnel', 'status'):
        if mode == 'status':
            print(json.dumps(get('/api/app'), ensure_ascii=False, indent=2))
            print('Jobs:', json.dumps(get('/api/jobs'), ensure_ascii=False))
            n_url = ngrok_url()
            cf_url = cloudflared_url()
            if n_url:
                print('ngrok URL:', n_url)
            if cf_url:
                print('Cloudflare URL:', cf_url)
            if not n_url and not cf_url:
                raise RuntimeError('No active tunnel URL found; check ngrok/cloudflared service logs.')
            return

        local = get('/api/app')
        cf_unit = (Path.home() / '.config/systemd/user/easylecture-cloudflared.service').is_file()
        ngrok_ok = False
        cf_ok = False
        last_ngrok_err = None
        last_cf_err = None
        for _ in range(30):
            n_url = ngrok_url()
            cf_url = cloudflared_url() if cf_unit else None
            if n_url and not ngrok_ok:
                try:
                    verify_public_url(n_url, local)
                    print('ngrok URL:', n_url)
                    print('Public URL response verified.')
                    ngrok_ok = True
                except (OSError, ValueError, RuntimeError) as exc:
                    last_ngrok_err = f'{n_url} ({exc})'
            if cf_url and not cf_ok:
                try:
                    verify_public_url(cf_url, local)
                    print('Cloudflare URL:', cf_url)
                    print('Cloudflare public URL response verified.')
                    cf_ok = True
                except (OSError, ValueError, RuntimeError) as exc:
                    last_cf_err = f'{cf_url} ({exc})'
            if (ngrok_ok and (not cf_unit or cf_ok)) or (cf_unit and cf_ok and last_ngrok_err is not None):
                if last_ngrok_err and not ngrok_ok:
                    print(f'Warning: ngrok verification skipped/failed: {last_ngrok_err}', file=sys.stderr)
                return
            time.sleep(1)
        if ngrok_ok or cf_ok:
            if last_ngrok_err and not ngrok_ok:
                print(f'Warning: ngrok verification failed: {last_ngrok_err}', file=sys.stderr)
            if last_cf_err and not cf_ok:
                print(f'Warning: Cloudflare verification failed: {last_cf_err}', file=sys.stderr)
            return
        details = '; '.join(x for x in [
            f'ngrok: {last_ngrok_err}' if last_ngrok_err else None,
            f'cloudflared: {last_cf_err}' if last_cf_err else None,
        ] if x)
        raise RuntimeError('Tunnel URL not verified; check service logs.' + (f' ({details})' if details else ''))
    else:
        raise ValueError('Unknown probe mode')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Do not dump authenticated request objects or configuration values.
        print(f'Deployment check failed: {exc}', file=sys.stderr)
        sys.exit(1)
