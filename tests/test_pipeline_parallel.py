import copy
import threading

from easylecture import pipeline, ocr
from test_system import fixtures


def test_speech_and_ocr_overlap_in_normal_pipeline(fixtures, tmp_path, monkeypatch):
    speech_started = threading.Event()
    ocr_started = threading.Event()
    original_build = pipeline.build_pages

    def speech(*args, **kwargs):
        speech_started.set()
        assert ocr_started.wait(10), 'OCR did not start while speech was running'
        return dict(status='complete', segments=[dict(id='t0', start=0., end=2., text='speech')])

    def build(*args, **kwargs):
        assert speech_started.wait(2)
        return original_build(*args, **kwargs)

    def recognize(*args, **kwargs):
        assert speech_started.is_set()
        ocr_started.set()
        return dict(status='complete', pages=[], cache_hits=0)

    monkeypatch.setattr(pipeline, 'transcribe', speech)
    monkeypatch.setattr(pipeline, 'build_pages', build)
    monkeypatch.setattr(ocr, 'recognize_pages', recognize)
    result = pipeline.process(fixtures['long_hold'], tmp_path / 'parallel',
                              ocr_language='en', diagnostic_reconstruction=False)
    assert result['transcript']['status'] == 'complete'
    assert result['timings']['transcript']['started_at_seconds'] < result['timings']['ocr']['finished_at_seconds']
    assert result['board_pages'][0]['transcript_ids'] == ['t0']


def test_first_page_ocr_starts_before_next_page_finishes(fixtures, tmp_path, monkeypatch):
    first_ocr_started = threading.Event()
    second_page_finished = threading.Event()
    original_build = pipeline.build_pages

    def build(*args, **kwargs):
        result = original_build(*args, **kwargs)
        first = result['pages'][0]
        second = copy.deepcopy(first)
        second['id'] = 'p00001'
        result['pages'] = [first, second]
        return result

    def restore(root, folder, pages, frames, config, policy, states, progress, **options):
        outputs = []
        for index, page in enumerate(pages):
            if index == 1:
                assert first_ocr_started.wait(2), 'First OCR waited for every page restoration'
                second_page_finished.set()
            frame = next(frame for frame in frames if frame['id'] == page['selected_frame_id'])
            item = dict(board_page_id=page['id'], image=frame['image'], status='original',
                        source_frame_ids=[frame['id']], provenance=None)
            options['page_ready'](page, item)
            outputs.append(item)
        return outputs

    def recognize(root, manifest, *args, **kwargs):
        page_id = manifest['board_pages'][0]['id']
        if page_id == 'p00000':
            first_ocr_started.set()
            assert second_page_finished.wait(2)
        return dict(status='complete', pages=[dict(board_page_id=page_id)], cache_hits=0,
                    inference_pages=1, runtime_counts=dict(gpu_calls=2))

    monkeypatch.setattr(pipeline, 'build_pages', build)
    monkeypatch.setattr(pipeline, 'restore_pages', restore)
    monkeypatch.setattr(ocr, 'recognize_pages', recognize)
    output = tmp_path / 'streamed'
    for _ in range(2):
        result = pipeline.process(fixtures['long_hold'], output, ocr_language='en',
                                  diagnostic_reconstruction=False)
        assert [page['board_page_id'] for page in result['ocr']['pages']] == ['p00000', 'p00001']
        assert result['ocr']['runtime_counts']['gpu_calls'] == 4
