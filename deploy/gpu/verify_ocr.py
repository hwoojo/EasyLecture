"""Compare warmed CPU and remote TensorRT OCR on identical images."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

import cv2
from easylecture.ocr import OCRConfig, RapidEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--images', type=Path, nargs='+', required=True)
    parser.add_argument('--url', default='http://127.0.0.1:18091')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    images = [cv2.imread(str(path)) for path in args.images]
    if any(image is None for image in images):
        raise ValueError('Cannot read input image')
    report = dict(conditions=dict(cpu_threads=4, warmup=1, repeats=args.repeats,
                                 images=[str(path) for path in args.images]), languages={})
    for language in ('ko', 'en'):
        config = OCRConfig(language=language)
        results = {}
        for backend in ('cpu', 'gpu'):
            os.environ.pop('EASYLECTURE_OCR_URL', None)
            if backend == 'gpu':
                os.environ['EASYLECTURE_OCR_URL'] = args.url
            start = time.perf_counter()
            engine = RapidEngine(config, directory=args.models)
            for image in images:
                engine(image)
            cold = time.perf_counter() - start
            rows = []
            for _ in range(args.repeats):
                for path, image in zip(args.images, images):
                    start = time.perf_counter()
                    output = engine(image)
                    rows.append(dict(image=path.name, elapsed_ms=(time.perf_counter()-start)*1000,
                                     output=output))
            results[backend] = dict(cold_load_and_warmup_seconds=cold,
                                    median_ms=statistics.median(row['elapsed_ms'] for row in rows),
                                    counts=engine.runtime_counts(), rows=rows)
        cpu = results['cpu']['rows']
        gpu = results['gpu']['rows']
        results['texts_equal'] = all([item['text'] for item in a['output']] ==
                                    [item['text'] for item in b['output']] for a, b in zip(cpu, gpu))
        report['languages'][language] = results
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({lang: dict(texts_equal=row['texts_equal'])
                      for lang, row in report['languages'].items()}))
    for lang, row in report['languages'].items():
        print(lang, 'CPU ms', row['cpu']['median_ms'], 'GPU ms', row['gpu']['median_ms'],
              'counts', row['gpu']['counts'])
    if any(row['gpu']['counts']['cpu_shape_fallback_calls'] for row in report['languages'].values()):
        raise RuntimeError('Benchmark inputs used CPU shape fallback')
    if not all(row['texts_equal'] for row in report['languages'].values()):
        raise RuntimeError('CPU/GPU recognized texts differ; inspect report')


if __name__ == '__main__':
    main()
