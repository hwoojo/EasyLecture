"""CUDA Whisper service using a JetPack-compatible CTranslate2 build."""
import argparse
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit

import ctranslate2
from faster_whisper import WhisperModel


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8091)
    args = parser.parse_args()
    supported = ctranslate2.get_supported_compute_types('cuda', 0)
    if 'int8_float16' not in supported:
        raise RuntimeError('CUDA int8_float16 is unavailable: ' + str(supported))
    models = {}
    for path in sorted(args.models.iterdir()):
        if path.is_dir() and not path.name.startswith('.') and (path / 'model.bin').is_file():
            models[path.name] = {file.name: digest(file) for file in sorted(path.iterdir()) if file.is_file()}
    identity = dict(backend='ctranslate2', device='cuda:0', compute_type='int8_float16',
                    ctranslate2=ctranslate2.__version__, faster_whisper=version('faster-whisper'),
                    ctranslate2_library_sha256=digest(Path('/opt/ct2/lib/libctranslate2.so.4')),
                    implementation_sha256=digest(Path(__file__)), models=models)
    metrics = dict(inference_count=0)
    current_model = None
    current_name = None
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/health':
                self.send(200, dict(identity=identity, metrics=dict(metrics)))
            else:
                self.send(404, dict(error='Unknown endpoint'))

        def do_POST(self):
            nonlocal current_model, current_name
            url = urlsplit(self.path)
            params = parse_qs(url.query)
            name = params.get('model', [''])[0]
            language = params.get('language', [None])[0]
            if url.path != '/transcribe' or name not in models:
                self.send(404, dict(error='Unknown model or endpoint'))
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if length <= 0:
                    self.send(411, dict(error='Audio Content-Length is required'))
                    return
                with tempfile.NamedTemporaryFile(suffix='.wav') as audio:
                    remaining = length
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError('Audio upload ended before Content-Length')
                        audio.write(chunk)
                        remaining -= len(chunk)
                    audio.flush()
                    with inference_lock:
                        started = time.monotonic()
                        if name != current_name:
                            current_model = None
                            current_name = None
                            gc.collect()
                            current_model = WhisperModel(str(args.models / name), device='cuda', device_index=0,
                                compute_type='int8_float16', cpu_threads=2, num_workers=1, local_files_only=True)
                            if current_model.model.device != 'cuda':
                                raise RuntimeError('Whisper did not load on CUDA')
                            current_name = name
                        segments, info = current_model.transcribe(audio.name, language=language,
                                                                  beam_size=5, vad_filter=True)
                        rows = [dict(start=segment.start, end=segment.end, text=segment.text) for segment in segments]
                        elapsed = time.monotonic() - started
                        metrics.update(inference_count=metrics['inference_count'] + 1,
                                       last_model=name, last_inference_seconds=round(elapsed, 3))
                self.send(200, dict(segments=rows, language=info.language,
                    language_probability=info.language_probability,
                    execution=dict(device='cuda:0', compute_type='int8_float16',
                                   elapsed_seconds=round(elapsed, 3), model=name)))
            except Exception as exc:
                self.send(500, dict(error=type(exc).__name__ + ': ' + str(exc)))

        def log_message(self, message, *values):
            print(message % values, flush=True)

    server = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
    print(json.dumps(dict(ready=True, identity=identity)), flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
