import io
import json

import cv2
import numpy as np
import pytest

from easylecture.gpu_client import RemotePerson
from deploy.gpu.person_model import preprocess, person_mask


def test_remote_person_preserves_input_and_checks_output_geometry(monkeypatch):
    image = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    expected = np.zeros((20, 30), np.uint8)
    expected[2:8, 4:15] = 255

    def open_request(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(json.dumps({'identity': {'backend': 'tensorrt', 'device': 'cuda:0',
                                                       'engine_sha256': 'engine-one'}}).encode())
        decoded = cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR)
        assert np.array_equal(decoded, image)
        assert request.full_url == 'http://worker:8090/person-mask'
        ok, encoded = cv2.imencode('.png', expected)
        assert ok
        return io.BytesIO(encoded.tobytes())

    monkeypatch.setattr('urllib.request.urlopen', open_request)
    client = RemotePerson('http://worker:8090/')
    assert client.identity['engine_sha256'] == 'engine-one'
    assert np.array_equal(client(image), expected > 0)


def test_remote_person_rejects_cpu_worker(monkeypatch):
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **kw: io.BytesIO(
        json.dumps({'identity': {'backend': 'cpu', 'device': 'cpu'}}).encode()))
    with pytest.raises(RuntimeError, match='CUDA'):
        RemotePerson('http://worker')


def test_remote_person_rejects_wrong_mask_shape(monkeypatch):
    def open_request(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(b'{"identity":{"backend":"tensorrt","device":"cuda:0"}}')
        return io.BytesIO(cv2.imencode('.png', np.zeros((3, 4), np.uint8))[1].tobytes())
    monkeypatch.setattr('urllib.request.urlopen', open_request)
    client = RemotePerson('http://worker')
    with pytest.raises(ValueError, match='shape'):
        client(np.zeros((10, 20, 3), np.uint8))


def test_raw_person_masks_remove_letterbox_and_restore_native_size():
    image = np.zeros((360, 640, 3), np.uint8)
    tensor, letterbox = preprocess(image)
    assert tensor.shape == (1, 3, 640, 640)
    assert letterbox == (1., 0., 140.)
    predictions = np.zeros((1, 116, 1), np.float32)
    predictions[0, :4, 0] = [320, 320, 200, 180]
    predictions[0, 4, 0] = .9
    predictions[0, 84:, 0] = 1.
    prototypes = np.ones((1, 32, 160, 160), np.float32)
    mask = person_mask([predictions, prototypes], image.shape, letterbox)
    assert mask.shape == (360, 640)
    assert mask[180, 320]
    assert not mask[0, 0]
    assert int(mask.sum()) == 200 * 180


def test_raw_nonperson_detections_do_not_occlude_board():
    predictions = np.zeros((1, 116, 1), np.float32)
    predictions[0, :4, 0] = [320, 320, 200, 180]
    predictions[0, 5, 0] = .9
    prototypes = np.ones((1, 32, 160, 160), np.float32)
    assert not person_mask([predictions, prototypes], (640, 640, 3), (1., 0., 0.)).any()
