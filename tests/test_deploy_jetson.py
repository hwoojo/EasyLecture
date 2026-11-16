"""Exercise the actual local deployment command with an isolated repo and fake SSH."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def deployment_repo(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    for name in ['scripts', 'easylecture', 'deploy', 'models', 'data']:
        (repo / name).mkdir()
    shutil.copy(ROOT / 'scripts/deploy-jetson.sh', repo / 'scripts/deploy-jetson.sh')
    for name in ['easylecture/server.py', 'deploy/remote.sh', 'models/index.json', 'pyproject.toml']:
        (repo / name).write_text('sample')
    (repo / 'data/private-video.mp4').write_text('must not ship')
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Test', '-c', 'user.email=test@example.com',
                    'commit', '-qm', 'fixture'], check=True)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    ssh = bin_dir / 'ssh'
    ssh.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys
with open(os.environ['SSH_RECORD'], 'a') as f:
    f.write(json.dumps(sys.argv[1:]) + '\\n')
if 'tar -xzf' in sys.argv[-1]:
    pathlib.Path(os.environ['SSH_ARCHIVE']).write_bytes(sys.stdin.buffer.read())
''')
    ssh.chmod(0o755)
    env = {**os.environ, 'PATH': str(bin_dir) + os.pathsep + os.environ['PATH'],
           'SSH_RECORD': str(tmp_path / 'calls.jsonl'), 'SSH_ARCHIVE': str(tmp_path / 'archive.tgz')}
    return repo, env


def run(repo, env, *args):
    return subprocess.run(['bash', 'scripts/deploy-jetson.sh', *args], cwd=repo, env=env,
                          capture_output=True, text=True)


def test_deploy_archive_identity_and_no_data(deployment_repo):
    repo, env = deployment_repo
    result = run(repo, env, 'deploy', 'team@jetson')
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in Path(env['SSH_RECORD']).read_text().splitlines()]
    assert len(calls) == 2
    assert calls[0][0] == calls[1][0] == 'team@jetson'
    archive = Path(env['SSH_ARCHIVE'])
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    assert calls[1][-1].endswith(f'python3.11 ocr,stt {commit} {checksum}')
    with tarfile.open(archive) as bundle:
        names = bundle.getnames()
    assert 'easylecture/server.py' in names
    assert 'deploy/remote.sh' in names
    assert not any(name.startswith('data/') or '.git' in name for name in names)


def test_dirty_or_untracked_code_stops_before_ssh(deployment_repo):
    repo, env = deployment_repo
    (repo / 'easylecture/new.py').write_text('uncommitted')
    result = run(repo, env, 'deploy', 'jetson')
    assert result.returncode != 0
    assert 'Commit' in result.stderr
    assert not Path(env['SSH_RECORD']).exists()


def test_status_logs_and_invalid_inputs(deployment_repo):
    repo, env = deployment_repo
    for action in ['status', 'logs']:
        assert run(repo, env, action, 'jetson').returncode == 0
    assert run(repo, env, 'rollback', 'jetson', '../../other').returncode == 2
    assert run(repo, env, 'status', '-oProxyCommand=bad').returncode == 2


@pytest.fixture
def remote_environment(tmp_path):
    release = '20261116T014531Z-4e7337bd01bc'
    next_dir = tmp_path / 'easylecture-service/releases' / release / 'deploy'
    next_dir.mkdir(parents=True)
    shutil.copy(ROOT / 'deploy/remote.sh', next_dir / 'remote.sh')
    config = tmp_path / '.config/easylecture'
    config.mkdir(parents=True)
    for name in ['service.env', 'ngrok.yml']:
        (config / name).write_text('configured')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for name in ['mkdir', 'flock', 'sed', 'cp', 'ln', 'readlink']:
        (bin_dir / name).symlink_to(shutil.which(name))
    for name, content in [('systemctl', 'exit 0'),
                          ('ngrok', 'echo unexpected-ngrok-call; exit 0')]:
        script = bin_dir / name
        script.write_text('#!/bin/bash\n' + content + '\n')
        script.chmod(0o755)
    env = {**os.environ, 'HOME': str(tmp_path), 'PATH': str(bin_dir)}
    return release, next_dir, bin_dir, env


def test_remote_reports_all_missing_dependencies_before_ngrok(remote_environment):
    release, next_dir, _, env = remote_environment
    result = subprocess.run(
        ['/bin/bash', str(next_dir / 'remote.sh'), 'activate', release, 'python3.11'],
        env=env,
        capture_output=True, text=True,
    )
    assert result.returncode == 1
    for name in ['ffmpeg', 'ffprobe', 'python3.11']:
        assert f'Required executable not found: {name}.' in result.stderr
    assert 'unexpected-ngrok-call' not in result.stdout


def test_failed_first_release_does_not_restore_a_nonexistent_release(remote_environment):
    release, next_dir, bin_dir, env = remote_environment
    # Existing prepared environment; readiness fails after switching current.
    venv = next_dir.parent / '.venv/bin'
    venv.mkdir(parents=True)
    python = venv / 'python'
    python.write_text('#!/bin/bash\n[[ "$2" != ready ]]\n')
    python.chmod(0o755)
    for name in ['ffmpeg', 'ffprobe']:
        (bin_dir / name).symlink_to('/bin/true')
    (bin_dir / 'systemctl').write_text(
        '#!/bin/bash\n[[ "$*" != *is-active* ]]\n')
    for name in ['easylecture.service', 'easylecture-ngrok.service']:
        (next_dir / name).write_text('fixture')
    result = subprocess.run(
        ['/bin/bash', str(next_dir / 'remote.sh'), 'rollback', release],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 1
    assert 'Restored previous release' not in result.stderr
    current = Path(env['HOME']) / 'easylecture-service/current'
    assert current.resolve(strict=True) == next_dir.parent
