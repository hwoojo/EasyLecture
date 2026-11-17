"""Evaluate predefined unused MIT clips using an isolated, fixed source snapshot."""
import json
import os
from pathlib import Path
import sys


def main():
    output = Path('experiments/heldout-yolo')
    plan = json.loads((output / 'plan.json').read_text())
    execution = json.loads((output / 'execution-code.json').read_text())
    snapshot = Path(execution['snapshot'])
    sys.path.insert(0, str(snapshot))
    from easylecture.pipeline import process
    from easylecture.storage import digest, write
    from easylecture.vision import Config

    for path, expected in execution['code_sha256'].items():
        if digest(snapshot / path) != expected:
            raise RuntimeError(f'Frozen code changed: {path}')
    model = Path('models/segmentation/yolo26n-seg.pt').resolve()
    report = dict(plan=plan, execution=execution, model_sha256=digest(model), cases=[])
    for lecture in plan['lectures']:
        source = Path(f'datasets/heldout-mit/lecture{lecture}-600-1200.mp4')
        completed = output / f'frozen-completed-{lecture}.json'
        runs = {}
        for mode in ('opencv', 'yolo'):
            os.environ.pop('EASYLECTURE_PERSON_URL', None)
            os.environ.pop('EASYLECTURE_PERSON_MODEL', None)
            if mode == 'yolo':
                os.environ['EASYLECTURE_PERSON_MODEL'] = str(model)
            folder = output / f'lecture{lecture}' / mode
            checkpoint = json.loads(completed.read_text()) if completed.exists() else None
            reuse = checkpoint == dict(code_sha256=execution['code_sha256'], source_sha256=digest(source))
            print('START', lecture, mode, flush=True)
            if mode == 'yolo' and reuse:
                manifest = json.loads((folder / 'manifest.json').read_text())
            else:
                rerun = ('page-restoration',) if mode == 'yolo' else ()
                manifest = process(source, folder, Config(**plan['config']), rerun=rerun,
                    diagnostic_reconstruction=False,
                    progress=lambda message: print(lecture, mode, message, flush=True))
            runs[mode] = dict(
                record=str(folder), source_sha256=manifest['source']['sha256'],
                source=manifest['source'], pages=manifest['board_pages'],
                restorations=manifest['page_reconstructions'],
                person_model=manifest.get('person_model'),
                visual_error=manifest.get('visual_error'),
            )
            if mode == 'yolo':
                write(completed, dict(code_sha256=execution['code_sha256'],
                                     source_sha256=manifest['source']['sha256']))
            print('DONE', lecture, mode, len(manifest['board_pages']), flush=True)
        report['cases'].append(dict(lecture=lecture, runs=runs))
        write(output / 'results.json', report)


if __name__ == '__main__':
    main()
