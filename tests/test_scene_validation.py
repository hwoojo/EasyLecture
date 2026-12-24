import numpy as np
import pytest
from easylecture.scene_validation import verify_scene_candidates


def candidate(fid, covered, equivalent=True):
    mask=np.zeros((10,10),bool);mask.flat[:covered]=True
    return dict(frame_id=fid,person_mask=mask,equivalent=equivalent)


def test_replaces_occluded_scene_only_with_equivalent_content():
    result=verify_scene_candidates([candidate('old',30),candidate('wrong',0,False),candidate('clear',1)],'old')
    assert result['selected_frame_id']=='clear'
    assert result['replaced']


def test_keeps_board_for_review_when_every_candidate_is_occluded():
    result=verify_scene_candidates([candidate('old',30),candidate('other',20)],'old')
    assert result['selected_frame_id']=='old'
    assert result['status']=='review_required'
    assert not result['replaced']


def test_clear_selected_scene_is_stable():
    result=verify_scene_candidates([candidate('old',1),candidate('other',0)],'old')
    assert result['selected_frame_id']=='old'


def test_does_not_replace_with_clear_but_different_writing():
    result=verify_scene_candidates([candidate('old',30),candidate('other',0,False)],'old')
    assert result['status']=='review_required'
    assert result['selected_frame_id']=='old'


def test_rejects_missing_selected_and_empty_mask():
    with pytest.raises(ValueError): verify_scene_candidates([candidate('other',0)],'old')
    with pytest.raises(ValueError): verify_scene_candidates([dict(frame_id='old',person_mask=[])],'old')
