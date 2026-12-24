"""Recheck YOLO selection on saved full-length lectures from the repository root."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from easylecture.person_segmentation import Yolo
from easylecture.scene_recovery import recover_page_scene
from easylecture.storage import digest, write
from easylecture.vision import Config


def main():
    detector = Yolo()
    output = Path('experiments/yolo-long-lectures')
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        model_sha256=digest(detector.model_path),
        recovery_sha256=digest(Path('easylecture/scene_recovery.py')),
        device='CPU',
        conditions='Frozen OpenCV pages; full-length sources; YOLO 640/confidence 0.25; model flags require visual review',
        cases=[],
    )
    for name in ('lecture01', 'lecture02-testing', 'lecture06-additional'):
        root = Path('experiments/ab-refinement/accepted') / name
        manifest = json.loads((root / 'manifest.json').read_text())
        frames = {frame['id']: frame for frame in manifest['source_frames']}
        folder = root / 'yolo-reselection-review'
        folder.mkdir(exist_ok=True)
        for page in manifest['board_pages']:
            started = time.monotonic()
            result = recover_page_scene(root, folder, page, frames,
                Config(**manifest['config']), detector, neighbor_pages=manifest['board_pages'])
            report['cases'].append(dict(
                lecture=name, source_sha256=manifest['source']['sha256'],
                duration=manifest['source']['duration'], page_id=page['id'],
                start=page['start'], end=page['end'],
                elapsed_seconds=time.monotonic()-started, result=result,
            ))
            write(output / 'results.json', report)
            print(name, page['id'], result['scene_recovery_status'],
                  result['verification']['selected_person_board_pixels'],
                  result['verification']['attempted_frames'], flush=True)


if __name__ == '__main__':
    main()
