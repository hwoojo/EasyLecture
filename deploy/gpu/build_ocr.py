"""Prepare OCR engines on the target Jetson before serving requests."""
import argparse
import json
from pathlib import Path
from ocr_models import prepare_engine


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--engines', type=Path, required=True)
    parser.add_argument('--names', nargs='+', default=['det', 'rec-ko', 'rec-en'])
    args = parser.parse_args()
    for name in args.names:
        engine, identity = prepare_engine(name, args.models, args.engines)
        print(json.dumps(dict(model=name, engine=str(engine), identity=identity)), flush=True)
