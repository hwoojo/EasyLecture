"""Deployment checks; secrets stay out of process arguments and output."""
import base64
import json
from pathlib import Path
import shlex
import sys
import time
import urllib.request
import urllib.parse


def settings():
    result = {}
    path = Path.home() / '.config/lecture2doc/service.env'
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
    if config.get('LECTURE2DOC_AUTH_PASSWORD'):
        pair = config.get('LECTURE2DOC_AUTH_USER', '') + ':' + config['LECTURE2DOC_AUTH_PASSWORD']
        headers['Authorization'] = 'Basic ' + base64.b64encode(pair.encode()).decode()
    request = urllib.request.Request(base + path, headers=headers)
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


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
        for _ in range(20 if mode == 'tunnel' else 1):
            try:
                # Inspector API is loopback-only. This is the actual active URL.
                with urllib.request.urlopen('http://127.0.0.1:4040/api/tunnels', timeout=3) as response:
                    tunnels = json.load(response)['tunnels']
                allowed = settings().get('LECTURE2DOC_ALLOWED_HOSTS', '').split(',')
                for tunnel in tunnels:
                    url = tunnel['public_url']
                    if url.startswith('https://') and urllib.parse.urlsplit(url).hostname in allowed:
                        print('ngrok URL:', url)
                        if mode == 'tunnel':
                            local = get('/api/app')
                            public = get('/api/app', base=url)
                            if local.get('deployment') != public.get('deployment'):
                                raise RuntimeError('Public URL points to a different release')
                            print('Public URL response verified.')
                        return
            except (OSError, ValueError):
                pass
            if mode == 'tunnel':
                time.sleep(1)
        raise RuntimeError('ngrok URL not verified; check ngrok service logs and domain settings.')
    else:
        raise ValueError('Unknown probe mode')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Do not dump authenticated request objects or configuration values.
        print(f'Deployment check failed: {exc}', file=sys.stderr)
        sys.exit(1)
