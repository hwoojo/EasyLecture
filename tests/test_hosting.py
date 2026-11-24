import pytest
from fastapi.testclient import TestClient

from easylecture.server import create_app


def test_public_hostname_and_same_origin_mutations(tmp_path, monkeypatch):
    monkeypatch.setenv('EASYLECTURE_ALLOWED_HOSTS', 'team.ngrok-free.app')
    with TestClient(create_app(tmp_path), base_url='https://team.ngrok-free.app') as client:
        assert client.get('/api/app').status_code == 200
        assert client.get('/api/app', headers={'Host': 'other.ngrok-free.app'}).status_code == 400
        # A nonexistent job distinguishes allowed requests (404) from rejected ones (403).
        path = '/api/jobs/' + 'a' * 24
        headers = {'X-EasyLecture': '1', 'Origin': 'https://team.ngrok-free.app'}
        assert client.delete(path, headers=headers).status_code == 404
        headers['Origin'] = 'https://unrelated.example'
        assert client.delete(path, headers=headers).status_code == 403
        assert client.delete(path).status_code == 403


def test_optional_auth_protects_assets_api_and_mutations(tmp_path, monkeypatch):
    monkeypatch.setenv('EASYLECTURE_AUTH_USER', 'team')
    monkeypatch.setenv('EASYLECTURE_AUTH_PASSWORD', 'demo-password')
    with TestClient(create_app(tmp_path)) as client:
        for path in ['/', '/static/app.js', '/api/app', '/api/jobs']:
            assert client.get(path).status_code == 401
            assert client.get(path, auth=('team', 'incorrect')).status_code == 401
            assert client.get(path, auth=('team', 'demo-password')).status_code == 200
        for value in ['Basic ???', 'Basic /w==', 'Bearer abc', '']:
            assert client.get('/api/app', headers={'Authorization': value}).status_code == 401
        assert client.delete('/api/jobs/' + 'a' * 24, headers={'X-EasyLecture': '1'}).status_code == 401
        assert client.delete('/api/jobs/' + 'a' * 24, auth=('team', 'demo-password')).status_code == 403


def test_local_default_and_configuration_errors(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get('/api/app').status_code == 200
        assert client.get('/api/app', headers={'Host': 'random.ngrok-free.app'}).status_code == 400
    monkeypatch.setenv('EASYLECTURE_ALLOWED_HOSTS', '*.ngrok-free.app')
    with pytest.raises(ValueError, match='HOSTS'):
        create_app(tmp_path)
    monkeypatch.delenv('EASYLECTURE_ALLOWED_HOSTS')
    monkeypatch.setenv('EASYLECTURE_AUTH_USER', 'team')
    with pytest.raises(ValueError, match='비밀번호'):
        create_app(tmp_path)


def test_trycloudflare_opt_in_coexists_with_allowed_hosts(tmp_path, monkeypatch):
    monkeypatch.setenv('EASYLECTURE_ALLOWED_HOSTS', 'team.ngrok-free.app')
    with TestClient(create_app(tmp_path), base_url='https://demo-abc.trycloudflare.com') as client:
        assert client.get('/api/app').status_code == 400
    monkeypatch.setenv('EASYLECTURE_ALLOW_TRYCLOUDFLARE', '1')
    with TestClient(create_app(tmp_path), base_url='https://demo-abc.trycloudflare.com') as client:
        assert client.get('/api/app').status_code == 200
        assert client.get('/api/app', headers={'Host': 'team.ngrok-free.app'}).status_code == 200
        assert client.get('/api/app', headers={'Host': 'nottrycloudflare.com'}).status_code == 400
        assert client.get('/api/app', headers={'Host': 'evil.example'}).status_code == 400
        path = '/api/jobs/' + 'a' * 24
        headers = {'X-EasyLecture': '1', 'Origin': 'https://demo-abc.trycloudflare.com'}
        assert client.delete(path, headers=headers).status_code == 404
        headers['Origin'] = 'https://other-xyz.trycloudflare.com'
        assert client.delete(path, headers=headers).status_code == 403


def test_deployment_metadata_is_returned(tmp_path, monkeypatch):
    import json
    from easylecture import server
    package = tmp_path / 'easylecture'
    package.mkdir()
    (package / 'static').mkdir()
    monkeypatch.setattr(server, '__file__', str(package / 'server.py'))
    metadata = {'release': 'demo-release', 'commit': 'abc123', 'archive_sha256': '1234'}
    (tmp_path / 'deployment.json').write_text(json.dumps(metadata))
    with TestClient(create_app(tmp_path / 'data')) as client:
        assert client.get('/api/app').json()['deployment'] == metadata
