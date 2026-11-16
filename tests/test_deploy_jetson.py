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
    assert calls[1][-1].endswith(f'python3.11 ocr {commit} {checksum}')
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
