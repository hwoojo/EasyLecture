import io
import json
import time
import urllib.error

import numpy as np
import pytest

from easylecture.gpu_client import CTCTop1, RemoteOCRSession
from easylecture.ocr import OCRConfig
from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode


def test_compact_gpu_ctc_output_preserves_decoder_results():
    probabilities = np.full((2, 6, 4), .01, np.float32)
    for batch, sequence in enumerate(([0, 1, 1, 0, 2, 3], [2, 2, 0, 1, 0, 0])):
        probabilities[batch, np.arange(6), sequence] = .95
    compact = CTCTop1(probabilities.argmax(axis=2), probabilities.max(axis=2))
    decoder = CTCLabelDecode(character=['a', 'b'])
    assert decoder(compact, False) == decoder(probabilities, False)


def test_remote_ocr_uses_compact_outputs_and_float32_input(monkeypatch):
    tensor = np.ones((1, 3, 48, 320), np.float32)
    def open_request(request, timeout):
        supplied = np.load(io.BytesIO(request.data), allow_pickle=False)
        assert np.array_equal(supplied, tensor)
        buffer = io.BytesIO()
        np.savez(buffer, indices=np.array([[0, 1, 1, 0, 2]], np.int32),
                 scores=np.full((1, 5), .9, np.float32))
        return io.BytesIO(buffer.getvalue())
    monkeypatch.setattr('urllib.request.urlopen', open_request)
    session = RemoteOCRSession('http://worker', 'rec-en', lambda x: None, {})
    result = session(tensor)
    assert result.argmax(2).tolist() == [[0, 1, 1, 0, 2]]
    assert session.gpu_calls == 1 and session.cpu_fallback_calls == 0


def test_unsupported_shape_retains_cpu_behavior_without_network(monkeypatch):
    sentinel = np.array([123])
    profile = [[1, 3, 48, 320], [6, 3, 48, 640], [6, 3, 48, 2048]]
    def forbidden(*args, **kwargs):
        raise AssertionError('Unsupported shape was sent to the worker')
    monkeypatch.setattr('urllib.request.urlopen', forbidden)
    session = RemoteOCRSession('http://worker', 'rec-en', lambda x: sentinel, {'profile': profile})
    assert session(np.zeros((1, 3, 48, 3000), np.float32)) is sentinel
    assert session.cpu_fallback_calls == 1 and session.gpu_calls == 0


def test_gpu_failure_is_reported_without_silent_cpu_fallback(monkeypatch):
    def fail(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 422, 'GPU failure', {}, io.BytesIO(b'{}'))
    monkeypatch.setattr('urllib.request.urlopen', fail)
    session = RemoteOCRSession('http://worker', 'det', lambda x: None, {})
    with pytest.raises(urllib.error.HTTPError):
        session(np.zeros((1, 3, 32, 32), np.float32))
    assert session.cpu_fallback_calls == 0


def test_model_cache_reuses_initialization_and_invalidates_changed_files(tmp_path, monkeypatch):
    import easylecture.ocr as ocr
    (tmp_path/'model.onnx').write_bytes(b'one')
    (tmp_path/'en.json').write_text(json.dumps({'files': {'det': {'path': 'model.onnx'}}}))
    created = []
    def construct(config, directory):
        result = object()
        created.append(result)
        return result
    monkeypatch.setenv('EASYLECTURE_OCR_MODELS', str(tmp_path))
    monkeypatch.delenv('EASYLECTURE_OCR_URL', raising=False)
    monkeypatch.setattr(ocr, 'RapidEngine', construct)
    ocr._cached_engine.cache_clear()
    try:
        first = ocr.get_engine(OCRConfig())
        assert ocr.get_engine(OCRConfig()) is first
        (tmp_path/'model.onnx').write_bytes(b'changed-model')
        assert ocr.get_engine(OCRConfig()) is not first
        assert len(created) == 2
    finally:
        ocr._cached_engine.cache_clear()


def test_compact_ctc_rejects_negative_indices():
    with pytest.raises(ValueError):
        CTCTop1(np.array([[-1]], np.int32), np.ones((1, 1), np.float32))
