import io
import json

import pytest

from easylecture.gpu_client import RemoteWhisper
from easylecture.storage import digest, stage
from easylecture.transcript import transcribe


def health(value):
    return io.BytesIO(json.dumps(dict(identity=value)).encode())


def test_whisper_streams_audio_and_checks_cuda_response(tmp_path, monkeypatch):
    audio = tmp_path / 'audio.wav'
    audio.write_bytes(b'wave-test-audio')
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **k: health(
        dict(backend='ctranslate2', device='cuda:0')))
    calls = []

    class Connection:
        def __init__(self, host, port, timeout):
            assert host == 'worker' and timeout is None

        def request(self, method, path, body, headers):
            assert method == 'POST' and path == '/transcribe?model=tiny&language=ko'
            assert hasattr(body, 'read') and body.read() == b'wave-test-audio'
            assert int(headers['Content-Length']) == audio.stat().st_size
            calls.append(True)

        def getresponse(self):
            response = io.BytesIO(json.dumps(dict(segments=[], execution=dict(device='cuda:0'))).encode())
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr('http.client.HTTPConnection', Connection)
    assert RemoteWhisper('http://worker').transcribe(audio, 'tiny', 'ko')['execution']['device'] == 'cuda:0'
    assert calls == [True]


def test_whisper_rejects_cpu_only_worker(monkeypatch):
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **k: health(
        dict(backend='ctranslate2', device='cpu')))
    with pytest.raises(RuntimeError, match='CUDA'):
        RemoteWhisper('http://worker')


def test_remote_transcript_has_distinct_cache_and_failure_is_retryable(tmp_path, monkeypatch):
    import easylecture.gpu_client as gpu
    import easylecture.transcript as transcript
    model = tmp_path / 'models' / 'tiny'
    model.mkdir(parents=True)
    (model / 'config.json').write_text('{}')
    (model / 'model.bin').write_bytes(b'model')
    files = {p.name: digest(p) for p in model.iterdir()}
    root = tmp_path / 'record'
    root.mkdir()
    (root / 'audio.wav').write_bytes(b'wave')
    monkeypatch.setenv('EASYLECTURE_WHISPER_MODELS', str(model.parent))
    monkeypatch.setenv('EASYLECTURE_WHISPER_URL', 'http://worker')
    monkeypatch.setattr(transcript, 'extract_audio', lambda *args: dict(image='audio.wav'))
    stage(root, 'transcript', ['source', ['tiny', files], None],
          lambda folder: dict(status='complete', segments=[], old_cpu_cache=True))
    calls = []

    class Worker:
        identity = dict(backend='ctranslate2', device='cuda:0', models=dict(tiny=files))

        def __init__(self, url):
            pass

        def transcribe(self, *args):
            calls.append(True)
            if len(calls) == 1:
                raise RuntimeError('GPU failure')
            return dict(language='en', language_probability=.99,
                        segments=[dict(start=0., end=1., text='speech')],
                        execution=dict(device='cuda:0', compute_type='int8_float16'))

    monkeypatch.setattr(gpu, 'RemoteWhisper', Worker)
    with pytest.raises(RuntimeError, match='GPU failure'):
        transcribe(root, root/'source.mp4', 'source', model='tiny')
    result = transcribe(root, root/'source.mp4', 'source', model='tiny')
    assert result['execution']['device'] == 'cuda:0'
    assert not result.get('old_cpu_cache')
    assert result['segments'][0]['id'] == 't000000'
    assert transcribe(root, root/'source.mp4', 'source', model='tiny') == result
    assert len(calls) == 2
