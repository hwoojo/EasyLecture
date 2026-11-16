"""Loopback app health check; works when optional Basic auth is enabled."""
import base64
import json
import os
import sys
import urllib.request


def main():
    headers = {}
    password = os.environ.get('EASYLECTURE_AUTH_PASSWORD')
    if password:
        pair = os.environ.get('EASYLECTURE_AUTH_USER', '') + ':' + password
        headers['Authorization'] = 'Basic ' + base64.b64encode(pair.encode()).decode()
    request = urllib.request.Request('http://127.0.0.1:8765/api/app', headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            value = json.load(response)
        return 0 if value.get('app') == 'easylecture' else 1
    except (OSError, ValueError):
        return 1


if __name__ == '__main__':
    sys.exit(main())
