import json

import cv2
import numpy as np

from easylecture.scene_recovery import adjacent_source_validity, recover_scene, scene_candidates
from easylecture.vision import Config
from test_scene_recovery import observations


def test_candidate_budget_reserves_adjacent_intervals_and_selected_frame():
    frames = {str(i): dict(id=str(i), time=float(i)) for i in range(60)}
    pages = [dict(id=str(i), start=i*20., end=(i+1)*20.,
                  selected_frame_id=str(i*20+10), source_frame_ids=[str(j) for j in range(i*20, (i+1)*20)])
             for i in range(3)]
    page = dict(pages[1], terminal_absence_evidence='evidence.npz', terminal_ink_mask='target.png')
    ids, origins = scene_candidates(page, frames, pages, 16)
    assert len(ids) == 16 and ids[0] == '30'
    assert {origins[fid] for fid in ids} == {'0', '1', '2'}
    assert len(set(ids)) == len(ids)
    legacy, _ = scene_candidates(pages[1], frames, pages, 16)
    assert all(20 <= int(fid) < 40 for fid in legacy)


def test_adjacent_source_requires_known_matching_content():
    ink = np.zeros((10, 20), bool)
    ink[2:5, 2:5] = True
    blank = np.full(ink.shape, -1., np.float32)
    positive = np.full_like(blank, -1.)
    positive[2:5, 2:5] = 5.
    blank[:, 10:] = 6.
    ink[2:5, 12:15] = True
    valid = adjacent_source_validity(ink, blank, positive)
    assert valid[2:5, 2:5].all()
    assert not valid[2:5, 12:15].any()
    assert not valid[7:, :10].any()


def test_content_equivalent_candidates_precede_generic_temporal_search():
    frames = {str(i): dict(id=str(i), time=float(i)) for i in range(100)}
    page = dict(id='p0', start=0., end=100., selected_frame_id='50',
                source_frame_ids=list(frames), content_equivalent_candidate_ids=['91', '93', '97'])
    ids, _ = scene_candidates(page, frames, [page], 8)
    assert ids[:4] == ['50', '91', '93', '97']
    assert len(ids) == 8


def test_region_selection_prefers_coherent_donor_over_fragmented_nearby_frame():
    frames, truth = observations([(0, 35), (20, 25), (65, 100), (65, 100)])
    result = recover_scene(frames, '0', np.ones(truth.shape[:2], bool))
    assert np.array_equal(result['image'], truth)
    assert np.unique(result['provenance'][frames[0]['person']]).tolist() == [2]
    for region in result['regions']:
        mask = result['region_map'] == region['id']
        assert int(mask.sum()) == region['pixels']
        assert len(np.unique(result['provenance'][mask])) == 1
        assert (result['witnesses'][mask] >= 0).all()
    assert np.array_equal(result['image'][~frames[0]['person']], frames[0]['image'][~frames[0]['person']])


def test_candidate_search_defers_composition_until_search_finishes(monkeypatch):
    import easylecture.scene_recovery as recovery

    frames, truth = observations([(0, 35), (65, 100), (65, 100)])
    def unexpected_composition(*args):
        raise AssertionError('Composition ran during single-frame search')
    monkeypatch.setattr(recovery, 'compose_regions', unexpected_composition)
    assert recover_scene(frames, '0', np.ones(truth.shape[:2], bool), allow_composition=False) is None


def adjacent_fixture(tmp_path, monkeypatch, *, erased=False, changed_visible=False,
                     unknown=False, camera=False, single=False):
    import easylecture.scene_recovery as recovery
    frames, truth = observations([(0, 35), (0, 0), (0, 0)])
    if erased:
        for frame in frames[1:]:
            frame['image'][45:50, 10:15] = 0
            frame['ink'][45:50, 10:15] = True
    if changed_visible:
        for frame in frames[1:]:
            frame['image'][42:52, 45:90] = 0
            frame['ink'][42:52, 45:90] = True
    sources = {}
    for index, frame in enumerate(frames):
        cv2.imwrite(str(tmp_path / f'{index}.png'), frame['image'])
        sources[str(index)] = dict(id=str(index), image=f'{index}.png', time=9. if index == 0 else 10.+index)
    target = truth[:, :, 0] < 100
    blank = np.where(target, -1., 8.).astype('float32')
    positive = np.where(target, 8., -1.).astype('float32')
    if unknown:
        blank[:, :35] = -1.
        positive[:, :35] = -1.
    np.savez(tmp_path / 'evidence.npz', last_blank_seconds=blank, last_positive_seconds=positive)
    cv2.imwrite(str(tmp_path / 'target.png'), target.astype('uint8') * 255)
    page = dict(id='p0', start=0., end=10., selected_frame_id='0', source_frame_ids=['0'],
                terminal_absence_evidence='evidence.npz', terminal_ink_mask='target.png')
    if camera:
        page['boundary_reason'] = 'camera_or_scene_change'
    neighbor = dict(id='p1', start=10., end=13., selected_frame_id='1',
                    source_frame_ids=['1'] if single else ['1', '2'])
    folder = tmp_path / 'output'
    folder.mkdir()
    masks = iter(frame['person'] for frame in frames)
    monkeypatch.setattr(recovery, 'register_candidate', lambda *args: np.eye(2, 3, dtype=np.float32))
    result = recovery.recover_page_scene(tmp_path, folder, page, sources, Config(board='whiteboard'),
        lambda image: next(masks), feature_observation=lambda fid, image: dict(ink=frames[int(fid)]['ink']),
        neighbor_pages=[page, neighbor])
    return result, cv2.imread(str(tmp_path / result['image'])), frames, truth, folder


def test_camera_cut_unknown_region_is_completed_from_two_observations(tmp_path, monkeypatch):
    result, image, _, truth, _ = adjacent_fixture(tmp_path, monkeypatch, unknown=True, camera=True)
    assert result['scene_recovery_status'] == 'composited'
    assert result['verification_status'] == 'passed'
    assert np.array_equal(image, truth)


def test_one_observation_cannot_resolve_camera_cut_unknown_region(tmp_path, monkeypatch):
    result, _, _, _, _ = adjacent_fixture(tmp_path, monkeypatch, unknown=True, camera=True, single=True)
    assert result['verification_status'] == 'review_required'


def test_unknown_region_cannot_cross_an_erasure_boundary(tmp_path, monkeypatch):
    result, _, _, _, _ = adjacent_fixture(tmp_path, monkeypatch, unknown=True)
    assert result['verification_status'] == 'review_required'


def test_adjacent_same_writing_can_supply_clear_source(tmp_path, monkeypatch):
    result, image, _, truth, folder = adjacent_fixture(tmp_path, monkeypatch)
    assert result['scene_recovery_status'] == 'reselected'
    assert result['selected_scene_id'] == '1'
    assert result['linked_page_ids'] == ['p1']
    assert result['verification_status'] == 'passed'
    assert np.array_equal(image, truth)
    evidence = json.loads((tmp_path / result['provenance']).read_text())
    assert evidence['candidate_pages']['1'] == 'p1'


def test_adjacent_future_writing_is_not_inserted_into_current_blank(tmp_path, monkeypatch):
    result, image, frames, _, _ = adjacent_fixture(tmp_path, monkeypatch, erased=True)
    assert result['verification_status'] == 'review_required'
    assert np.array_equal(image[45:50, 10:15], frames[0]['image'][45:50, 10:15])


def test_adjacent_page_with_different_visible_content_is_rejected(tmp_path, monkeypatch):
    result, image, frames, _, _ = adjacent_fixture(tmp_path, monkeypatch, changed_visible=True)
    assert result['scene_recovery_status'] == 'unresolved'
    assert result['linked_page_ids'] == []
    assert np.array_equal(image, frames[0]['image'])


def test_region_provenance_supports_nonfirst_selected_frame():
    frames, truth = observations([(0, 35), (65, 100), (65, 100)])
    result = recover_scene([frames[2], frames[0], frames[1]], '0', np.ones(truth.shape[:2], bool))
    assert np.array_equal(result['image'], truth)
    assert (result['provenance'][~frames[0]['person']] == 1).all()


def test_normal_pipeline_passes_all_page_candidates_to_recovery(tmp_path, monkeypatch):
    from easylecture import pipeline, person_segmentation, scene_recovery
    video = tmp_path / 'board.mp4'
    image = np.full((180, 320, 3), 230, np.uint8)
    cv2.putText(image, 'BOARD TEST', (20, 90), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 5, (320, 180))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(image)
    writer.release()
    weights = tmp_path / 'model.pt'
    weights.write_bytes(b'test-model')
    monkeypatch.delenv('EASYLECTURE_PERSON_URL', raising=False)
    monkeypatch.setenv('EASYLECTURE_PERSON_MODEL', str(weights))
    monkeypatch.setattr(person_segmentation, 'Yolo', lambda path: lambda image: np.zeros(image.shape[:2], bool))
    original = scene_recovery.recover_page_scene
    received = []

    def recover(*args, **kwargs):
        received.append([page['id'] for page in kwargs['neighbor_pages']])
        return original(*args, **kwargs)

    monkeypatch.setattr(scene_recovery, 'recover_page_scene', recover)
    result = pipeline.process(video, tmp_path / 'record', Config(board='whiteboard', analysis_width=320),
                              diagnostic_reconstruction=False)
    assert received
    assert all(ids == [page['id'] for page in result['board_pages']] for ids in received)
    assert all(page['verification_status'] == 'passed' for page in result['page_reconstructions'])


def test_camera_search_reaches_representatives_beyond_immediate_neighbors():
    frames = {str(i): dict(id=str(i), time=float(i)) for i in range(60)}
    pages = [dict(id=str(i), start=i*10., end=(i+1)*10.,
                  selected_frame_id=str(i*10+8), source_frame_ids=[str(j) for j in range(i*10, (i+1)*10)],
                  boundary_reason='camera_or_scene_change') for i in range(6)]
    for item in pages:
        item['source_frame_ids'] = [item['selected_frame_id']]
    pages[3]['boundary_reason'] = 'confirmed_erasure_or_revision'
    page = dict(pages[0], terminal_absence_evidence='evidence', terminal_ink_mask='ink')
    ids, origins = scene_candidates(page, frames, pages, 20)
    assert '38' in ids
    assert all(origins[fid] not in {'4', '5'} for fid in ids)
    assert len(ids) <= 20


def test_partial_donor_conflict_does_not_block_independently_verified_original(tmp_path, monkeypatch):
    import easylecture.scene_recovery as recovery

    frames, truth = observations([(0, 35), (65, 100), (0, 0)])
    frames[1]['ink'][44:50, 10:25] = True
    frames[1]['image'][44:50, 10:25] = 0
    # The partially visible donor introduces a conflicting inscription hidden in the base.
    assert recover_scene(frames, '0', np.ones(truth.shape[:2], bool))['status'] != 'reselected'
    sources = {}
    for index, frame in enumerate(frames):
        cv2.imwrite(str(tmp_path / f'{index}.png'), frame['image'])
        sources[str(index)] = dict(id=str(index), time=float(index), image=f'{index}.png')
    page = dict(id='p0', selected_frame_id='0', source_frame_ids=list(sources))
    folder = tmp_path / 'out'
    folder.mkdir()
    masks = iter(frame['person'] for frame in frames)
    monkeypatch.setattr(recovery, 'register_candidate', lambda *args: np.eye(2, 3, dtype=np.float32))
    result = recovery.recover_page_scene(tmp_path, folder, page, sources, Config(),
        lambda image: next(masks), feature_observation=lambda fid, image: dict(ink=frames[int(fid)]['ink']))
    assert result['scene_recovery_status'] == 'reselected'
    assert result['selected_scene_id'] == '2'
    assert np.array_equal(cv2.imread(str(tmp_path / result['image'])), truth)
    provenance = json.loads((tmp_path / result['provenance']).read_text())
    assert provenance['source_index'] == ['0', '2']


def test_camera_chain_preserves_existing_candidates_when_budget_is_full():
    frames = {str(i): dict(id=str(i), time=float(i)) for i in range(120)}
    pages = [dict(id=str(i), start=i*20., end=(i+1)*20., selected_frame_id=str(i*20+10),
                  source_frame_ids=[str(j) for j in range(i*20, (i+1)*20)],
                  boundary_reason='camera_or_scene_change') for i in range(6)]
    page = dict(pages[2], terminal_absence_evidence='evidence', terminal_ink_mask='ink')
    full, _ = scene_candidates(page, frames, pages, 20)
    local, _ = scene_candidates(page, frames, pages[1:4], 20)
    assert full == local
