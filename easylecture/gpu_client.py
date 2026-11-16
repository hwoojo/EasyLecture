"""Person-mask and OCR clients for a private Jetson TensorRT worker."""
import json
import urllib.request

import cv2
import numpy as np


class RemotePerson:
    def __init__(self, base_url, timeout=60):
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        with urllib.request.urlopen(self.base_url + '/health', timeout=5) as response:
            self.identity = json.load(response)['identity']
        if self.identity.get('backend') != 'tensorrt' or self.identity.get('device') != 'cuda:0':
            raise RuntimeError('Person worker did not confirm TensorRT CUDA execution')

    def __call__(self, image):
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise ValueError('Cannot encode person segmentation input')
        request = urllib.request.Request(self.base_url + '/person-mask', data=encoded.tobytes(),
                                         headers={'Content-Type': 'image/png'}, method='POST')
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            mask = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != image.shape[:2]:
            raise ValueError('GPU worker returned an invalid mask shape')
        return mask > 0


class CTCTop1:
    """Compact TensorRT top-1 outputs consumed by RapidOCR's CTC decoder."""
    def __init__(self, indices, scores):
        self.indices = np.asarray(indices)
        self.scores = np.asarray(scores)
        if self.indices.ndim != 2 or self.indices.shape != self.scores.shape:
            raise ValueError('Invalid CTC output dimensions')
        if self.indices.dtype.kind not in 'iu' or (self.indices < 0).any() or not np.isfinite(self.scores).all():
            raise ValueError('Invalid CTC output values')

    def argmax(self, axis):
        if axis != 2:
            raise ValueError('CTC class axis must be 2')
        return self.indices

    def max(self, axis):
        if axis != 2:
            raise ValueError('CTC class axis must be 2')
        return self.scores


class RemoteOCRSession:
    """Execute network layers on TensorRT while RapidOCR keeps its text decoding."""
    def __init__(self, base_url, name, fallback, identity, timeout=60):
        self.base_url = base_url.rstrip('/')
        self.name = name
        self.fallback = fallback
        self.identity = identity
        self.timeout = timeout
        self.gpu_calls = 0
        self.cpu_fallback_calls = 0

    def __getattr__(self, name):
        return getattr(self.fallback, name)

    def __call__(self, tensor):
        import io
        import urllib.error
        profile = self.identity.get('profile')
        if profile:
            minimum, _, maximum = profile
            if len(tensor.shape) != len(minimum) or any(size < low or size > high for size, low, high
                                                       in zip(tensor.shape, minimum, maximum)):
                self.cpu_fallback_calls += 1
                return self.fallback(tensor)
        payload = io.BytesIO()
        np.save(payload, np.ascontiguousarray(tensor, dtype=np.float32), allow_pickle=False)
        request = urllib.request.Request(self.base_url + '/ocr/' + self.name,
                                         data=payload.getvalue(),
                                         headers={'Content-Type': 'application/octet-stream'}, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = np.load(io.BytesIO(response.read()), allow_pickle=False)
        except urllib.error.HTTPError as exc:
            if exc.code == 409:
                detail = json.loads(exc.read())
                if detail.get('error') == 'shape_outside_profile':
                    self.cpu_fallback_calls += 1
                    return self.fallback(tensor)
            raise
        self.gpu_calls += 1
        if self.name.startswith('rec-'):
            try:
                return CTCTop1(result['indices'], result['scores'])
            finally:
                result.close()
        if result.ndim != 4 or result.shape[0] != tensor.shape[0]:
            raise ValueError('GPU worker returned an invalid detection tensor')
        return result


class RemoteWhisper:
    """Stream a WAV file to the private CUDA speech service."""
    def __init__(self, base_url):
        self.base_url = base_url.rstrip('/')
        with urllib.request.urlopen(self.base_url + '/health', timeout=5) as response:
            self.identity = json.load(response)['identity']
        if self.identity.get('backend') != 'ctranslate2' or self.identity.get('device') != 'cuda:0':
            raise RuntimeError('Whisper worker did not confirm CTranslate2 CUDA execution')

    def transcribe(self, audio_path, name, language=None):
        import http.client
        from urllib.parse import urlencode, urlsplit
        url = urlsplit(self.base_url)
        connection_class = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
        connection = connection_class(url.hostname, url.port, timeout=None)
        parameters = dict(model=name)
        if language:
            parameters['language'] = language
        path = url.path.rstrip('/') + '/transcribe?' + urlencode(parameters)
        try:
            with audio_path.open('rb') as audio:
                connection.request('POST', path, body=audio,
                    headers={'Content-Type': 'audio/wav', 'Content-Length': str(audio_path.stat().st_size)})
                response = connection.getresponse()
                result = json.load(response)
            if response.status != 200:
                raise RuntimeError('Whisper GPU request failed: ' + result.get('error', str(response.status)))
            if result.get('execution', {}).get('device') != 'cuda:0':
                raise RuntimeError('Whisper response did not confirm CUDA execution')
            return result
        finally:
            connection.close()
