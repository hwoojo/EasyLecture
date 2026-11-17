import cv2
import numpy as np
import pytest
from easylecture.scene_recovery import recover_scene


def observations(occlusions):
    image=np.full((60,100,3),220,np.uint8)
    cv2.putText(image,'ABC',(8,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2)
    ink=image[:,:,0]<100
    result=[]
    for i,(x1,x2) in enumerate(occlusions):
        person=np.zeros(ink.shape,bool);person[:,x1:x2]=True
        frame=image.copy();frame[person]=20
        result.append(dict(id=str(i),image=frame,person=person,ink=ink&~person,valid=np.ones_like(ink)))
    return result,image


def test_research_prefers_a_clean_observed_frame():
    frames,truth=observations([(0,35),(0,0)])
    result=recover_scene(frames,'0',np.ones(truth.shape[:2],bool))
    assert result['status']=='reselected'
    assert result['selected_frame_id']=='1'
    assert np.array_equal(result['image'],truth)


def test_composes_complementary_observations_with_two_witnesses():
    frames,truth=observations([(0,35),(65,100),(65,100)])
    result=recover_scene(frames,'0',np.ones(truth.shape[:2],bool))
    assert result['status']=='composited'
    assert np.array_equal(result['image'],truth)
    assert not result['unresolved'].any()


def test_unseen_region_stays_original_and_is_reported():
    frames,truth=observations([(0,35),(0,20),(0,20)])
    result=recover_scene(frames,'0',np.ones(truth.shape[:2],bool))
    assert result['status']=='partial'
    assert result['unresolved'][:,:20].all()
    assert np.array_equal(result['image'][:,:20],frames[0]['image'][:,:20])


def test_does_not_copy_a_single_unwitnessed_donor():
    frames,truth=observations([(0,35),(65,100)])
    result=recover_scene(frames,'0',np.ones(truth.shape[:2],bool))
    assert result['status']=='unresolved'


def test_rejects_different_visible_writing():
    frames,truth=observations([(0,15),(0,0)])
    frames[1]['ink'][40:50,20:90]=True
    result=recover_scene(frames,'0',np.ones(truth.shape[:2],bool))
    assert result['status']=='unresolved'
    assert result['rejected'][0]['reason']=='different_visible_writing'


@pytest.mark.parametrize("shift", [(3, -2), (38, -8)])
def test_registration_tracks_board_despite_moving_person(shift):
    from easylecture.scene_recovery import register_candidate
    rng=np.random.default_rng(4)
    base=np.full((300,480,3),230,np.uint8)
    for x,y in rng.integers([30,30],[440,270],size=(120,2)):
        cv2.putText(base,'x',(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.3,(40,80,40),1)
    donor=cv2.warpAffine(base,np.float32([[1,0,shift[0]],[0,1,shift[1]]]),(480,300),borderValue=(230,230,230))
    a=np.zeros(base.shape[:2],bool);a[100:290,10:100]=True
    b=np.zeros_like(a);b[100:290,330:450]=True
    base[a]=10;donor[b]=10
    transform=register_candidate(base,donor,a,b)
    assert transform is not None
    assert np.allclose(transform[:,2],shift,atol=.5)


def test_untextured_board_cannot_supply_registration_proof():
    from easylecture.scene_recovery import register_candidate
    image=np.full((100,200,3),230,np.uint8);mask=np.zeros(image.shape[:2],bool)
    assert register_candidate(image,image,mask,mask) is None


def test_application_path_marks_unknown_without_fabricating_writing(tmp_path):
    from easylecture.page_restore import restore_pages
    from easylecture.vision import Config
    frames,_=observations([(0,35)])
    cv2.imwrite(str(tmp_path/'source.png'),frames[0]['image'])
    folder=tmp_path/'out';folder.mkdir()
    source=dict(id='f0',image='source.png',time=0.)
    page=dict(id='p00000',scene=0,start=0.,end=1.,selected_frame_id='f0',source_frame_ids=['f0'])
    result=restore_pages(tmp_path,folder,[page],[source],Config(board='whiteboard'),scene_detector=lambda image:np.ones(image.shape[:2],bool))[0]
    assert result['status']=='partial'
    assert result['scene_recovery_status']=='unresolved'
    rendered=cv2.imread(str(tmp_path/result['image']))
    assert np.array_equal(rendered,frames[0]['image'])
    assert result['verification_status']=='review_required'
    retained=cv2.imread(str(tmp_path/result['retained_source_image']))
    assert np.array_equal(retained,frames[0]['image'])
    assert (tmp_path/result['provenance']).is_file()
    for artifact in result['artifacts']:assert (tmp_path/artifact).is_file()


def test_disabled_reconstruction_does_not_invoke_detector(tmp_path):
    from easylecture.page_restore import restore_pages
    from easylecture.vision import Config
    folder=tmp_path/'out';folder.mkdir()
    source=dict(id='f0',image='source.png',time=0.)
    page=dict(id='p00000',scene=0,start=0.,end=1.,selected_frame_id='f0',source_frame_ids=['f0'])
    def detector(image):raise AssertionError('Disabled reconstruction invoked detector')
    result=restore_pages(tmp_path,folder,[page],[source],Config(reconstruction=False),scene_detector=detector)[0]
    assert result['reason']=='reconstruction_disabled'


def test_person_observation_has_its_own_cache_and_excludes_actor_ink(tmp_path):
    from easylecture.pages import observations
    from easylecture.vision import Config
    image=np.full((100,200,3),230,np.uint8)
    cv2.putText(image,'TEST',(30,65),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),2)
    cv2.imwrite(str(tmp_path/'frame.png'),image)
    frames=[dict(id='f',image='frame.png',time=0.)]
    config=Config(board='whiteboard')
    baseline=observations(tmp_path,tmp_path,frames,config)
    calls=[]
    def person(fid,full,shape):
        calls.append(fid)
        return np.ones(shape,bool)
    filtered=observations(tmp_path,tmp_path,frames,config,person_observation=person,person_signature='model-one')
    count=int(np.prod(filtered['shape']))
    assert np.unpackbits(filtered['mask'][0],count=count).all()
    assert not np.unpackbits(filtered['ink'][0],count=count).any()
    assert np.unpackbits(baseline['ink'][0],count=count).any()
    observations(tmp_path,tmp_path,frames,config,person_observation=person,person_signature='model-one')
    assert calls==['f']
    observations(tmp_path,tmp_path,frames,config,person_observation=person,person_signature='model-two')
    assert calls==['f','f']


def test_person_observation_reuses_saved_opencv_measurements(tmp_path, monkeypatch):
    import easylecture.pages as pages
    from easylecture.vision import Config
    image = np.full((100, 200, 3), 230, np.uint8)
    cv2.putText(image, 'TEST', (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.imwrite(str(tmp_path / 'frame.png'), image)
    frames = [dict(id='f', image='frame.png', time=0.)]
    config = Config(board='whiteboard')
    baseline = pages.observations(tmp_path, tmp_path, frames, config)
    def forbidden(*args, **kwargs):
        raise AssertionError('OpenCV features were recomputed')
    monkeypatch.setattr(pages, 'measure_features', forbidden)
    observed = pages.observations(tmp_path, tmp_path, frames, config,
        person_observation=lambda fid, image, shape: np.zeros(shape, bool), person_signature='gpu-model')
    assert np.array_equal(baseline['ink'], observed['ink'])
    assert np.array_equal(baseline['mask'], observed['mask'])
    reader = pages.opencv_feature_reader(tmp_path, frames, config)
    assert reader('f', image)['ink'].shape == image.shape[:2]
    cropped = Config(board='whiteboard', roi=(.1, 0., .9, 1.))
    assert pages.opencv_feature_reader(tmp_path, frames, cropped)('f', image) is None


def test_secondary_verification_does_not_mask_opencv_foreground(tmp_path, monkeypatch):
    from easylecture.scene_recovery import recover_page_scene
    from easylecture.vision import Config
    image = np.full((100, 200, 3), 230, np.uint8)
    cv2.putText(image, 'TEST', (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.imwrite(str(tmp_path / 'source.png'), image)
    folder = tmp_path / 'out'
    folder.mkdir()
    source = dict(id='f0', image='source.png', time=0.)
    page = dict(id='p00000', selected_frame_id='f0', source_frame_ids=['f0'])
    features = dict(ink=image[:, :, 0] < 100, foreground=np.ones(image.shape[:2], bool))
    result = recover_page_scene(tmp_path, folder, page, {'f0': source}, Config(),
        lambda image: np.zeros(image.shape[:2], bool), feature_observation=lambda fid, image: features)
    assert result['verification_status'] == 'passed'
    assert result['verification']['attempted_frames'] == 1
    assert np.array_equal(cv2.imread(str(tmp_path / result['image'])), image)


def test_secondary_verification_ignores_people_outside_board(tmp_path):
    from easylecture.scene_recovery import recover_page_scene
    from easylecture.vision import Config
    image = np.full((100, 200, 3), 230, np.uint8)
    cv2.imwrite(str(tmp_path / 'source.png'), image)
    mask = np.zeros((100, 200), np.uint8)
    mask[20:80, 60:180] = 255
    cv2.imwrite(str(tmp_path / 'board.png'), mask)
    folder = tmp_path / 'out'
    folder.mkdir()
    source = dict(id='f0', image='source.png', time=0.)
    page = dict(id='p00000', selected_frame_id='f0', source_frame_ids=['f0'], analysis_board_mask='board.png')
    def detector(image):
        person = np.zeros(image.shape[:2], bool)
        person[:, :30] = True
        return person
    result = recover_page_scene(tmp_path, folder, page, {'f0': source}, Config(), detector)
    assert result['verification_status'] == 'passed'
    assert result['verification']['selected_person_board_pixels'] == 0


def test_secondary_verification_stops_after_clear_equivalent_frame(tmp_path, monkeypatch):
    import easylecture.scene_recovery as recovery
    from easylecture.vision import Config
    frames, truth = observations([(0, 35), (0, 0), (0, 0)])
    sources = {}
    for index, frame in enumerate(frames):
        cv2.imwrite(str(tmp_path / (str(index) + '.png')), frame['image'])
        sources[frame['id']] = dict(id=frame['id'], image=str(index)+'.png', time=float(index))
    folder = tmp_path / 'out'
    folder.mkdir()
    page = dict(id='p00000', selected_frame_id='0', source_frame_ids=['0', '1', '2'])
    calls = []
    def detector(image):
        index = len(calls)
        calls.append(index)
        return frames[index]['person']
    monkeypatch.setattr(recovery, 'register_candidate', lambda *args: np.eye(2, 3, dtype=np.float32))
    result = recovery.recover_page_scene(tmp_path, folder, page, sources, Config(board='whiteboard'), detector,
        feature_observation=lambda fid, image: dict(ink=frames[int(fid)]['ink']))
    assert result['scene_recovery_status'] == 'reselected'
    assert result['verification_status'] == 'passed'
    assert result['selected_scene_id'] == '1'
    assert len(calls) == 2
    assert np.array_equal(cv2.imread(str(tmp_path / result['image'])), truth)


def test_composition_keeps_selected_original_as_separate_artifact(tmp_path, monkeypatch):
    import easylecture.scene_recovery as recovery
    from easylecture.vision import Config
    frames, truth = observations([(0, 35), (65, 100), (65, 100)])
    sources = {}
    for index, frame in enumerate(frames):
        cv2.imwrite(str(tmp_path / (str(index) + '.png')), frame['image'])
        sources[frame['id']] = dict(id=frame['id'], image=str(index)+'.png', time=float(index))
    folder = tmp_path / 'out'
    folder.mkdir()
    page = dict(id='p00000', selected_frame_id='0', source_frame_ids=['0', '1', '2'])
    masks = iter(frame['person'] for frame in frames)
    monkeypatch.setattr(recovery, 'register_candidate', lambda *args: np.eye(2, 3, dtype=np.float32))
    result = recovery.recover_page_scene(tmp_path, folder, page, sources, Config(board='whiteboard'),
        lambda image: next(masks), feature_observation=lambda fid, image: dict(ink=frames[int(fid)]['ink']))
    assert result['scene_recovery_status'] == 'composited'
    assert np.array_equal(cv2.imread(str(tmp_path / result['image'])), truth)
    assert np.array_equal(cv2.imread(str(tmp_path / result['retained_source_image'])), frames[0]['image'])


def test_temporal_regions_block_erased_strokes_without_blocking_whole_frame():
    from easylecture.scene_recovery import temporal_source_validity
    ink = np.zeros((30, 60), bool)
    ink[10:20, 10:15] = True
    ink[10:20, 40:45] = True
    blank = np.full(ink.shape, -1., np.float32)
    positive = np.full(ink.shape, -1., np.float32)
    blank[7:23, 7:18] = 9.
    valid = temporal_source_validity(ink, 5., blank, positive)
    assert not valid[10:20, 10:15].any()
    assert valid[10:20, 40:45].all()
    assert valid[0, 59]


def test_temporal_regions_block_old_blank_over_new_writing():
    from easylecture.scene_recovery import temporal_source_validity
    ink = np.zeros((20, 40), bool)
    blank = np.full(ink.shape, -1., np.float32)
    positive = np.full(ink.shape, -1., np.float32)
    positive[5:10, 20:25] = 10.
    valid = temporal_source_validity(ink, 4., blank, positive)
    assert not valid[5:10, 20:25].any()
    assert valid[:, :10].all()


def test_terminal_target_prevents_blank_donors_covering_new_strokes():
    frames, truth = observations([(0, 35), (65, 100), (65, 100)])
    for frame in frames[1:]:
        frame['image'][:, :35] = 220
        frame['ink'][:, :35] = False
    target = np.zeros(truth.shape[:2], bool)
    target[45:50, 10:15] = True
    result = recover_scene(frames, '0', np.ones(truth.shape[:2], bool), terminal_ink=target)
    assert result['unresolved'][target].all()


def test_neighborhood_witness_preserves_stroke_with_one_pixel_alignment_error():
    frames, truth = observations([(0, 35), (65, 100), (65, 100)])
    frames[2]['image'] = cv2.warpAffine(frames[2]['image'], np.float32([[1,0,1],[0,1,0]]),
                                       (100, 60), borderValue=(220,220,220))
    result = recover_scene(frames, '0', np.ones(truth.shape[:2], bool))
    assert result['status'] == 'composited'
    assert np.array_equal(result['image'], truth)


def test_page_composition_crosses_barrier_only_in_unchanged_regions(tmp_path, monkeypatch):
    import easylecture.scene_recovery as recovery
    from easylecture.vision import Config
    frames, truth = observations([(0, 35), (65, 100), (65, 100)])
    for frame in frames[1:]:
        frame['image'][45:50, 10:15] = 0
        frame['ink'][45:50, 10:15] = True
    sources = {}
    for index, frame in enumerate(frames):
        cv2.imwrite(str(tmp_path / (str(index) + '.png')), frame['image'])
        sources[frame['id']] = dict(id=frame['id'], image=str(index)+'.png',
                                    time=10. if index == 0 else float(index))
    blank = np.full(truth.shape[:2], -1., np.float32)
    blank[40:55, 5:20] = 9.
    np.savez(tmp_path / 'evidence.npz', last_blank_seconds=blank,
             last_positive_seconds=np.full_like(blank, -1.))
    cv2.imwrite(str(tmp_path / 'target.png'), (truth[:, :, 0] < 100).astype('uint8') * 255)
    page = dict(id='p00000', selected_frame_id='0', source_frame_ids=['0', '1', '2'],
                writing_loss_barriers=[5.], terminal_absence_evidence='evidence.npz',
                terminal_ink_mask='target.png')
    folder = tmp_path / 'out'
    folder.mkdir()
    masks = iter(frame['person'] for frame in frames)
    monkeypatch.setattr(recovery, 'register_candidate', lambda *args: np.eye(2, 3, dtype=np.float32))
    result = recovery.recover_page_scene(tmp_path, folder, page, sources, Config(board='whiteboard'),
        lambda image: next(masks), feature_observation=lambda fid, image: dict(ink=frames[int(fid)]['ink']))
    actual = cv2.imread(str(tmp_path / result['image']))
    assert result['scene_recovery_status'] == 'partial'
    assert np.array_equal(actual[:, :5], truth[:, :5])
    assert np.array_equal(actual[45:50, 10:15], frames[0]['image'][45:50, 10:15])
    assert result['verification_status'] == 'review_required'


def test_opencv_feature_reader_maps_hd_and_roi_and_deep_signature(tmp_path):
    import easylecture.pages as pages
    from easylecture.vision import Config, small
    hd = np.full((720, 1280, 3), 230, np.uint8)
    cv2.putText(hd, 'HD ROI', (320, 360), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    cv2.imwrite(str(tmp_path / 'hd.png'), hd)
    frames = [dict(id='f0', image='hd.png', time=0.)]
    cfg = Config(board='whiteboard', roi=(0.1, 0.2, 0.8, 0.6))
    pages.observations(tmp_path, tmp_path, frames, cfg)
    reader = pages.opencv_feature_reader(tmp_path, frames, cfg)
    mapped = reader('f0', hd)
    assert mapped is not None
    assert mapped['ink'].shape == (720, 1280)
    assert mapped['ink'][144:576, 128:1152].any()
    assert not mapped['ink'][:144, :].any()
    assert not mapped['ink'][:, :128].any()

    # Deep mode observation cache with ink_signature is read independently.
    deep_ink = np.zeros(small(hd, cfg).shape[:2], bool)
    deep_ink[10:20, 10:20] = True
    pages.observations(
        tmp_path, tmp_path, frames, cfg,
        ink_observation=lambda img, shape: deep_ink,
        ink_signature={'name': 'deep-test'},
    )
    deep_reader = pages.opencv_feature_reader(tmp_path, frames, cfg, ink_signature={'name': 'deep-test'})
    deep_mapped = deep_reader('f0', hd)
    assert deep_mapped is not None and deep_mapped['ink'].sum() > 0


def test_recover_page_scene_skips_ink_when_clear_and_downscales_fallback_and_caches_orb(tmp_path, monkeypatch):
    import easylecture.scene_recovery as recovery
    import easylecture.vision as vision
    from easylecture.vision import Config

    hd = np.full((720, 1280, 3), 220, np.uint8)
    rng = np.random.default_rng(9)
    for idx, (x, y) in enumerate(rng.integers([40, 40], [1200, 680], size=(80, 2))):
        cv2.putText(hd, f'M{idx}', (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.imwrite(str(tmp_path / '0.png'), hd)
    cv2.imwrite(str(tmp_path / '1.png'), cv2.warpAffine(hd, np.float32([[1, 0, 3], [0, 1, -2]]), (1280, 720), borderValue=(220, 220, 220)))
    board_mask = np.zeros((360, 640), np.uint8)
    board_mask[10:-10, 10:-10] = 255
    cv2.imwrite(str(tmp_path / 'board.png'), board_mask)
    sources = {'0': dict(id='0', image='0.png', time=0.), '1': dict(id='1', image='1.png', time=1.)}
    page = dict(id='p00000', selected_frame_id='0', source_frame_ids=['0', '1'], analysis_board_mask='board.png')

    # 1. Clear selected frame must skip both feature_observation and measure_features.
    calls = []
    out_clear = tmp_path / 'clear'
    out_clear.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(vision, 'measure_features', lambda *a, **kw: calls.append(1) or {})
        res_clear = recovery.recover_page_scene(
            tmp_path, out_clear, page, sources, Config(board='whiteboard'),
            lambda im: np.zeros(im.shape[:2], bool),
            feature_observation=lambda fid, im: calls.append(fid),
        )
    assert res_clear['verification_status'] == 'passed'
    assert calls == []

    # 2. Fallback measure_features runs at analysis_width (640), not full 1280.
    measured_widths = []
    orig_mf = vision.measure_features
    def spy_mf(im, board='auto'):
        measured_widths.append(im.shape[1])
        return orig_mf(im, board)
    monkeypatch.setattr(vision, 'measure_features', spy_mf)

    recovery._register_orb_state()['cache'].clear()
    orb_calls = []
    det = recovery._register_orb_state()['detector']
    orig_detect = det.detectAndCompute
    class SpyDet:
        def detectAndCompute(self, im, mask):
            orb_calls.append(1)
            return orig_detect(im, mask)
    monkeypatch.setitem(recovery._register_orb_state(), 'detector', SpyDet())

    occ = np.zeros((720, 1280), bool)
    occ[200:500, 100:250] = True
    masks = iter([occ, np.zeros((720, 1280), bool)])
    out_occ = tmp_path / 'occ'
    out_occ.mkdir()
    res_occ = recovery.recover_page_scene(
        tmp_path, out_occ, page, sources, Config(board='whiteboard'),
        lambda im: next(masks),
    )
    assert measured_widths == [640, 640]
    assert res_occ['scene_recovery_status'] == 'reselected'
    # Second call to register_candidate with same base reuses cached ORB features.
    occ_dilated = cv2.dilate(occ.astype('uint8'), np.ones((9, 9), np.uint8)).astype(bool)
    assert recovery.register_candidate(hd, cv2.imread(str(tmp_path / '1.png')), occ_dilated, np.zeros((720, 1280), bool)) is not None
    assert len(orb_calls) == 2


def test_pipeline_person_cache_is_bounded_and_reuses_recent_masks(tmp_path, monkeypatch):
    import easylecture.pipeline as pipeline
    import easylecture.person_segmentation as segmentation
    import easylecture.media as media

    video = tmp_path / 'clip.mp4'
    video.write_bytes(b'stub')
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    frames = []
    for i in range(66):
        img = np.full((32, 48, 3), 200, np.uint8)
        img[0, 0] = (i, i * 2 % 256, i * 3 % 256)
        name = f'f{i:02d}.png'
        cv2.imwrite(str(out_dir / name), img)
        frames.append(dict(id=f'f{i:06d}', time=i * 0.5, pts=i, time_base='1/2',
                           decode_index=i, image=name, width=48, height=32))
    monkeypatch.setattr(media, 'probe', lambda p: dict(width=48, height=32, duration=33.0, fps=2.0,
                                                       codec='h264', audio=False, audio_codec=None))
    monkeypatch.setattr(media, 'extract', lambda src, root, folder, s: frames)
    monkeypatch.setattr(pipeline, 'analyze', lambda *a, **kw: dict(metrics=[], states=[]))
    monkeypatch.setattr(pipeline, 'build_pages', lambda *a, **kw: dict(pages=[dict(id='p00000', scene=0, start=0., end=33.,
        selected_frame_id='f000000', source_frame_ids=[f['id'] for f in frames])], events=[]))

    calls = []
    def fake_yolo(path):
        def detect(image):
            calls.append(tuple(int(v) for v in image[0, 0]))
            out = np.zeros(image.shape[:2], bool)
            out[4:10, 4:10] = True
            return out
        return detect

    def capture_restore(root, folder, pages, frms, config, policy=None, states=(), progress=None, **opts):
        detect = opts['scene_detector']
        loaded = [cv2.imread(str(root / f['image'])) for f in frms]
        # Fill 64 entries (0..63), hit 63, then insert 64 and 65 (evicting 0 and 1).
        for im in loaded[:64]:
            assert detect(im)[5, 5]
        assert detect(loaded[63])[5, 5]
        assert len(calls) == 64
        detect(loaded[64])
        detect(loaded[65])
        assert detect(loaded[63])[5, 5]  # Still cached
        assert len(calls) == 66
        detect(loaded[0])  # Evicted -> recomputed
        assert len(calls) == 67
        return []

    weights = tmp_path / 'model.pt'
    weights.write_bytes(b'w')
    monkeypatch.delenv('EASYLECTURE_PERSON_URL', raising=False)
    monkeypatch.setenv('EASYLECTURE_PERSON_MODEL', str(weights))
    monkeypatch.setattr(segmentation, 'Yolo', fake_yolo)
    monkeypatch.setattr(pipeline, 'restore_pages', capture_restore)
    pipeline.process(video, tmp_path / 'out', diagnostic_reconstruction=False)
