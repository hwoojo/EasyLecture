import sys
from pathlib import Path

import cv2
import numpy as np

from easylecture.vision import Config, camera_evidence, measure_features, rank_candidates, small
from easylecture.reconstruct import _inconsistent

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fixtures import board


def test_dim_whiteboard_polarity_and_connected_writing():
    white=board(2,white=True)
    white=(white.astype(float)*.55).astype(np.uint8)
    m=measure_features(small(white,Config()))
    assert m['board']=='whiteboard' and m['board_confidence']>.12
    # Strongly shaded but unobscured writing must not be classified wholesale as a person.
    assert m['foreground'].mean()<.02
    assert m['ink'].sum()>500
    black=measure_features(small(board(2),Config()))
    assert black['board']=='blackboard' and black['ink'].sum()>500


def test_readable_board_beats_sharp_striped_foreground():
    clean=board(2,white=True)
    h,w=clean.shape[:2]
    illumination=np.linspace(.6,.9,w)[None,:,None]
    clean=(clean*illumination).astype(np.uint8)
    covered=clean.copy()
    cv2.rectangle(covered,(180,120),(500,710),(60,60,150),-1)
    for y in range(150,700,10):
        cv2.line(covered,(185,y),(495,y),(170,170,210),3)
    observations={};metrics=[]
    for i,im in enumerate([clean,clean,covered,covered]):
        m=measure_features(small(im,Config()))
        fid=str(i);observations[fid]=(np.packbits(m['ink']),np.packbits(m['foreground']))
        metrics.append(dict(id=fid,time=i,occlusion=float(m['foreground'].mean()),
                            motion_fraction=0.,ink_sharpness=m['ink_sharpness']))
    ranking=rank_candidates(metrics,observations,m['ink'].shape)
    assert ranking[0]['source_frame_id'] in ('0','1')


def test_background_motion_vs_moving_actor():
    rng=np.random.default_rng(7)
    background=np.full((240,400,3),140,np.uint8)
    for x,y in rng.integers([20,20],[380,220],size=(180,2)):
        cv2.circle(background,(int(x),int(y)),2,(35,35,35),-1)
    a=background.copy();b=background.copy()
    a[70:230,80:180]=rng.integers(0,255,(160,100,3),dtype=np.uint8)
    b[70:230,130:230]=a[70:230,80:180]
    ma=np.zeros((240,400),bool);mb=ma.copy()
    ma[65:235,75:185]=True;mb[65:235,125:235]=True
    moving,info=camera_evidence(a,b,ma,mb)
    assert not moving
    translated=cv2.warpAffine(background,np.float32([[1,0,6],[0,1,3]]),(400,240))
    moving,info=camera_evidence(background,translated)
    assert moving and info['verified']


def test_local_writing_conflicts_not_diluted_by_canvas():
    a=np.zeros((180,320),bool);b=a.copy();b[60,60:100]=True
    shared=np.ones_like(a)
    assert _inconsistent(a,b,shared)
    contrast_a=np.zeros(a.shape,np.uint8);contrast_b=contrast_a.copy();contrast_b[b]=9
    # A weak threshold fluctuation alone is not evidence of a changed inscription.
    assert not _inconsistent(a,b,shared,contrast_a,contrast_b)
    contrast_b[b]=30
    assert _inconsistent(a,b,shared,contrast_a,contrast_b)


def test_navy_clothing_does_not_become_board_illumination():
    image=board(2,white=True)
    cv2.fillPoly(image,[np.array([[180,350],[400,300],[650,710],[110,710]])],(65,48,30))
    for y in range(370,700,14):cv2.line(image,(200,y),(430,y),(130,130,125),3)
    m=measure_features(small(image,Config()),'whiteboard')
    # A dark blue garment occupying the lower board must remain foreground,
    # including its solid lower corner, rather than being fitted as shading.
    assert m['foreground'][350:380,90:120].mean()>.95
    clean=measure_features(small(board(2,white=True),Config()),'whiteboard')['ink']
    visible=clean & ~m['foreground']
    assert visible.sum()>100
    assert (visible & m['ink']).sum()/visible.sum()>.95


def test_foreground_core_is_distinct_from_compositing_safety_margin():
    image=np.full((240,400,3),190,np.uint8)
    image[80:230,150:260]=(30,45,75)
    m=measure_features(image,'whiteboard')
    assert m['foreground_core'][100:200,170:240].all()
    assert (m['foreground'] & ~m['foreground_core']).sum()>500
    assert not np.any(m['foreground_core'] & ~m['foreground'])


def test_batched_tile_colors_match_per_tile_median_on_odd_sizes():
    import pytest
    from easylecture.vision import _fit_tile_colors
    rng = np.random.default_rng(11)
    for shape in [(20, 25, 3), (333, 555, 3)]:
        image = rng.integers(30, 230, shape, dtype=np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for polarity in ('whiteboard', 'blackboard'):
            _, batched = _fit_tile_colors(image, gray, polarity)
            percentiles = (60, 90) if polarity == 'whiteboard' else (10, 40)
            expected = []
            for y in range(0, shape[0], 32):
                for x in range(0, shape[1], 32):
                    tile, g = image[y:y+32, x:x+32], gray[y:y+32, x:x+32]
                    lo, hi = np.percentile(g, percentiles)
                    expected.append(np.median(tile[(g >= lo) & (g <= hi)], axis=0))
            assert np.array_equal(batched, np.asarray(expected))
    with pytest.raises(ValueError):
        Config(roi=(float('nan'), 0.0, 1.0, 1.0)).validate()
    with pytest.raises(ValueError):
        Config(roi=(0.0, 0.0, 1.0)).validate()


def test_camera_evidence_reuses_orb_features_for_repeated_reference(monkeypatch):
    import easylecture.vision as vision
    rng = np.random.default_rng(17)
    base = np.full((240, 400, 3), 180, np.uint8)
    for x, y in rng.integers([20, 20], [380, 220], size=(180, 2)):
        cv2.circle(base, (int(x), int(y)), 2, (35, 35, 35), -1)
    vision._orb_state()['cache'].clear()
    calls = []
    detector = vision._orb_state()['detector']
    original_detect = detector.detectAndCompute
    class CountingDetector:
        def detectAndCompute(self, img, mask):
            calls.append(1)
            return original_detect(img, mask)
    monkeypatch.setitem(vision._orb_state(), 'detector', CountingDetector())
    for dx in (4, 6, 8):
        shifted = cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, 2]]), (400, 240))
        moving, info = camera_evidence(base, shifted)
        assert moving and info['verified']
    # base is computed once + 3 shifted frames = 4 calls instead of 6.
    assert len(calls) == 4


def test_analyze_reuses_stable_background_without_changing_results(tmp_path):
    from easylecture.vision import analyze
    clean = board(2, white=True)
    frames = []
    for i in range(6):
        im = clean.copy()
        if i >= 3:
            cv2.putText(im, 'NEW', (280, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
        name = f'frame-{i}.png'
        cv2.imwrite(str(tmp_path / name), im)
        frames.append(dict(id=f'f{i}', time=i * 0.5, image=name))
    result = analyze(tmp_path, frames, Config(board='whiteboard'), 3.0)
    assert len(result['states']) == 2
    assert result['states'][0]['boundary_reason'] == 'writing_progress'
