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
