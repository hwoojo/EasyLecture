"""Run paired scene evaluations on the repository's saved lecture clips."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from easylecture.pipeline import process
from easylecture.vision import Config


CASES = {
    'physics': 'experiments/darmstadt-audit/physics-fast',
    'erase': 'experiments/darmstadt-audit/erase-fast',
    'digital': 'experiments/darmstadt-audit/digital-fast',
    'stanford': 'experiments/scene-selection/stanford-application',
}


def evaluate(source, config, output):
    for mode in ('opencv', 'yolo'):
        os.environ.pop('EASYLECTURE_PERSON_URL', None)
        os.environ.pop('EASYLECTURE_PERSON_MODEL', None)
        if mode == 'yolo':
            os.environ['EASYLECTURE_PERSON_MODEL'] = str(
                Path('models/segmentation/yolo26n-seg.pt').resolve())
        folder = output / mode
        if (folder / 'manifest.json').exists():
            print('Existing result', folder, flush=True)
            continue
        print('START', folder, flush=True)
        result = process(source, folder, config, diagnostic_reconstruction=False)
        print('DONE', folder, result['elapsed_seconds'],
              'pages', len(result['board_pages']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiments/scene-utility'))
    args = parser.parse_args()
    for name, reference in CASES.items():
        record = Path(reference)
        manifest = json.loads((record / 'manifest.json').read_text())
        evaluate(record / manifest['source']['path'], Config(**manifest['config']), args.out / name)
    evaluate(Path('datasets/external-boards/stanford-180.mp4'),
             Config(board='whiteboard'), args.out / 'empty')


if __name__ == '__main__':
    main()
