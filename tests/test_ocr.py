import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from easylecture.ocr import OCRConfig, RapidEngine, annotate_record, recognize_pages
from easylecture.server import create_app
from easylecture.storage import digest, read, write


class Engine:
    identity = {"engine": "test-fixture", "model_hash": "test-only"}

    def __init__(self):
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        assert image[0, 0, 0] == 180  # B, never A.
        return [dict(polygon=[[2, 3], [20, 3], [20, 12], [2, 12]], text="실제 원문 <b>", score=.6),
                dict(polygon=[[22, 3], [30, 3], [30, 12], [22, 12]], text="low", score=.2)]


def record(root):
    root.mkdir()
    a = np.full((80, 100, 3), 50, np.uint8)
    b = np.full_like(a, 180)
    cv2.imwrite(str(root / "a.png"), a)
    cv2.imwrite(str(root / "b.png"), b)
    manifest = dict(source={"path": "a.png", "name": "test"}, playback="a.png",
                    source_frames=[dict(id="f1", image="a.png", time=7.25)],
                    config=dict(roi=[.1, .25, .8, .5]), board_states=[], reconstructed_boards=[],
                    board_pages=[dict(id="p1", selected_frame_id="f1")], page_reconstruction_status="complete",
                    page_reconstructions=[dict(board_page_id="p1", image="b.png", source_frame_ids=["f1"], provenance=None)])
    write(root / "manifest.json", manifest)
    return manifest


def test_native_coordinates_B_input_and_cache(tmp_path):
    m = record(tmp_path / "record")
    before = copy.deepcopy(m)
    engine = Engine()
    result = recognize_pages(tmp_path / "record", m, engine=engine)
    assert result["cache_hits"] == 0 and result["inference_pages"] == 1
    assert result["elapsed_seconds"] >= 0
    page = result["pages"][0]
    assert page["input"]["output"] == "B"
    assert page["input"]["sha256"] == digest(tmp_path / "record/b.png")
    assert page["regions"][0]["bbox"] == [12, 23, 19, 10]
    assert page["regions"][0]["review"]
    assert page["text"] == "실제 원문 <b>"
    patch = cv2.imread(str(tmp_path / "record" / page["regions"][0]["image"]))
    assert patch.shape == (10, 19, 3) and (patch == 180).all()
    assert m == before
    cached = recognize_pages(tmp_path / "record", m, engine=engine)
    assert cached["cache_hits"] == 1 and cached["inference_pages"] == 0
    assert engine.calls == 1
    forced = recognize_pages(tmp_path / "record", m, force=True, engine=engine)
    assert forced["pages"][0]["json_file"] != page["json_file"]
    assert (tmp_path / "record" / page["json_file"]).exists()
    m["config"]["roi"] = [.2, .25, .7, .5]
    recognize_pages(tmp_path / "record", m, engine=engine)
    assert engine.calls == 3


def test_missing_models_and_language(tmp_path):
    with pytest.raises(FileNotFoundError):
        RapidEngine(OCRConfig(), directory=tmp_path)
    with pytest.raises(ValueError):
        OCRConfig(language="auto").validate()


def test_artifacts_allowed_but_unlisted_file_blocked(tmp_path):
    root = tmp_path / "record"
    m = record(root)
    m["ocr"] = recognize_pages(root, m, engine=Engine())
    write(root / "manifest.json", m)
    (root / "private.txt").write_text("private")
    with TestClient(create_app(tmp_path / "data", root)) as client:
        base = "/api/jobs/000000000000000000000001/files/"
        for artifact in m["ocr"]["pages"][0]["artifacts"]:
            assert client.get(base + artifact).status_code == 200
        assert client.get(base + "private.txt").status_code == 404


def test_snapshot_preserves_baseline(tmp_path, monkeypatch):
    from easylecture import ocr
    root = tmp_path / "before"
    record(root)
    original = (root / "manifest.json").read_bytes()
    actual = ocr.recognize_pages
    monkeypatch.setattr(ocr, "recognize_pages", lambda root, m, config, progress, force:
                        actual(root, m, config, progress, force, engine=Engine()))
    result = annotate_record(root, output=tmp_path / "after")
    assert result["product_version"] == "V1"
    assert (root / "manifest.json").read_bytes() == original
    assert "ocr" not in read(root / "manifest.json")
    assert read(tmp_path / "after/manifest.json")["ocr"]["status"] == "complete"
    with pytest.raises(ValueError):
        annotate_record(root, output=tmp_path / "after")


def test_ocr_elapsed_includes_all_pages(tmp_path):
    import time
    class SlowEngine(Engine):
        def __call__(self, image):
            time.sleep(.025)
            return super().__call__(image)
    root = tmp_path / 'two-pages'
    manifest = record(root)
    manifest['board_pages'].append(dict(id='p2', selected_frame_id='f1'))
    manifest['page_reconstructions'].append(dict(board_page_id='p2', image='b.png', source_frame_ids=['f1'], provenance=None))
    result = recognize_pages(root, manifest, engine=SlowEngine())
    assert result['inference_pages'] == 2
    assert result['elapsed_seconds'] >= sum(page['elapsed_seconds'] for page in result['pages']) - .003
