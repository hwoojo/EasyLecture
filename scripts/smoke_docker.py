"""Upload a synthetic board, verify processing and re-check after restart.

Requires the project's local Python environment (OpenCV, NumPy, requests).
OCR mode expects the English models to have been prepared in the container.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:18765')
    parser.add_argument('--ocr', action='store_true')
    parser.add_argument('--job', help='Verify an existing job after restarting the app')
    args = parser.parse_args()
    base = args.base_url.rstrip('/')
    session = requests.Session()
    session.headers.update({'Origin': base, 'x-easylecture': '1'})
    if os.environ.get('EASYLECTURE_AUTH_PASSWORD'):
        session.auth = (os.environ.get('EASYLECTURE_AUTH_USER', ''),
                        os.environ['EASYLECTURE_AUTH_PASSWORD'])
    def get(path):
        response = session.get(base+path, timeout=15)
        response.raise_for_status()
        return response.json()
    assert get('/api/app')['app'] == 'easylecture'
    job = args.job
    if not job:
        with tempfile.TemporaryDirectory(prefix='easylecture-container-smoke-') as temp:
            path = Path(temp)/'container-smoke.mp4'
            image = np.full((720, 1280, 3), 245, np.uint8)
            cv2.putText(image, 'Lecture container test', (90, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, (15, 15, 15), 3)
            cv2.putText(image, 'Function and derivative', (90, 320),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (15, 15, 15), 3)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (1280, 720))
            if not writer.isOpened():
                raise RuntimeError('Cannot create synthetic video')
            for _ in range(60):
                writer.write(image)
            writer.release()
            with path.open('rb') as handle:
                response = session.post(base+'/api/jobs',
                    files={'video': ('container-smoke.mp4', handle, 'video/mp4')},
                    data={'board': 'whiteboard', 'make_playback': 'true',
                          'ocr_language': 'en' if args.ocr else ''}, timeout=30)
                response.raise_for_status()
                job = response.json()['id']
        for _ in range(120):
            state = get('/api/jobs/'+job)
            if state['status'] in ('complete', 'failed'):
                break
            time.sleep(1)
        assert state['status'] == 'complete', state
    manifest = get('/api/jobs/'+job+'/manifest')
    assert manifest['board_pages'], 'No board pages'
    assert manifest['playback'] != manifest['source']['path'], 'FFmpeg conversion did not complete'
    response = session.get(base+'/api/jobs/'+job+'/files/'+manifest['playback'],
                           headers={'Range': 'bytes=0-127'}, timeout=15)
    response.raise_for_status()
    assert response.content, 'No playback bytes'
    if args.ocr:
        assert manifest['ocr']['status'] == 'complete', manifest['ocr']
        text = ' '.join(page['text'] for page in manifest['ocr']['pages'])
        assert 'Lecture' in text, text
    print(json.dumps(dict(job=job, pages=len(manifest['board_pages']),
                          ocr=manifest.get('ocr', {}).get('status'),
                          playback_verified=True,
                          existing_job_check=bool(args.job)), indent=2))


if __name__ == '__main__':
    main()
