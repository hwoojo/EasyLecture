"""Person-mask client for a private Jetson TensorRT worker."""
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
