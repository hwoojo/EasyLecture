import cv2
import numpy as np
import pytest

from easylecture.pages import group_pages, overlapping_writing
from easylecture.vision import Config


def board_mask(shape):
    height, width = shape
    ink = np.zeros(shape, np.uint8)
    for y in [.25, .5, .75]:
        cv2.line(ink, (int(width*.25), int(height*y)),
                 (int(width*.75), int(height*y)), 1, max(2, height//100))
    return ink.astype(bool)


@pytest.mark.parametrize('shape', [(180, 320), (360, 640)])
@pytest.mark.parametrize('scale', [.8, 1.2])
def test_same_writing_survives_camera_zoom(shape, scale):
    before = board_mask(shape)
    height, width = shape
    transform = cv2.getRotationMatrix2D((width/2, height/2), 0, scale).astype(np.float32)
    after = cv2.warpAffine(before.astype(np.uint8), transform, (width, height),
                           flags=cv2.INTER_NEAREST).astype(bool)
    masks = np.zeros(shape, bool)
    assert overlapping_writing(before, after, masks, masks, transform)
    inks = [before]*12 + [after]*20
    frames = [dict(id=str(i), time=i*.5) for i in range(len(inks))]
    data = dict(ink=np.array([np.packbits(ink) for ink in inks]),
                mask=np.zeros((len(inks), np.packbits(masks).size), np.uint8),
                sharp=np.ones(len(inks))*40, shape=shape)
    metrics = [dict(id='12', event='camera_motion', camera=dict(
        verified=True, transform=transform.tolist(), scale=scale, rotation_degrees=0))]
    result = group_pages(frames, data, Config(), len(inks)*.5, metrics)
    assert len(result['pages']) == 1
    assert result['events'][0]['kind'] == 'analysis_camera_alignment'


def test_zoom_losing_visible_writing_requires_a_new_view():
    before = board_mask((180, 320))
    transform = cv2.getRotationMatrix2D((160, 90), 0, 3).astype(np.float32)
    after = cv2.warpAffine(before.astype(np.uint8), transform, (320, 180),
                           flags=cv2.INTER_NEAREST).astype(bool)
    mask = np.zeros(before.shape, bool)
    assert not overlapping_writing(before, after, mask, mask, transform)


def test_different_writing_cannot_supply_zoom_continuity():
    before = board_mask((180, 320))
    transform = cv2.getRotationMatrix2D((160, 90), 0, .8).astype(np.float32)
    after = np.roll(cv2.warpAffine(before.astype(np.uint8), transform, (320, 180),
                                 flags=cv2.INTER_NEAREST).astype(bool), 15, axis=0)
    mask = np.zeros(before.shape, bool)
    assert not overlapping_writing(before, after, mask, mask, transform)
