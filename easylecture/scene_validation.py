"""Verify scene candidates without dropping a board when all are occluded.

Person segmentation is evidence for review, not a ground-truth scene label.
Only candidates independently declared content-equivalent may replace a scene.
"""
import numpy as np


def verify_scene_candidates(candidates, selected_id, *, max_person_fraction=.01):
    """Candidates supply a person mask already cropped to the board ROI.

    `equivalent` comes from content validation, not from the person detector.
    A scene with a person over the board is conservatively marked for review;
    this does not establish that the person covers writing.
    """
    if not 0 <= max_person_fraction <= 1:
        raise ValueError('max_person_fraction must be between 0 and 1')
    rows = []
    seen = set()
    for candidate in candidates:
        fid = candidate['frame_id']
        if fid in seen:
            raise ValueError('Duplicate candidate frame ID')
        seen.add(fid)
        mask = np.asarray(candidate['person_mask'])
        if mask.ndim != 2 or not mask.size:
            raise ValueError('Expected a nonempty board-ROI person mask')
        fraction = float(mask.astype(bool).mean())
        rows.append(dict(frame_id=fid, person_roi_fraction=fraction,
                         equivalent=bool(candidate.get('equivalent', False)),
                         clear=fraction <= max_person_fraction))
    selected = next((r for r in rows if r['frame_id'] == selected_id), None)
    if selected is None:
        raise ValueError('Selected scene must be included in candidates')
    eligible = [r for r in rows if r['clear'] and
                (r['frame_id'] == selected_id or r['equivalent'])]
    if selected['clear']:
        chosen = selected
    elif eligible:
        chosen = min(eligible, key=lambda r:r['person_roi_fraction'])
    else:
        chosen = selected
    return dict(selected_frame_id=chosen['frame_id'],
                status='verified' if chosen['clear'] else 'review_required',
                reason='low_person_presence_in_board_roi' if chosen['clear'] else
                       'no_clear_content_equivalent_scene',
                replaced=chosen['frame_id'] != selected_id,
                candidates=rows, threshold=max_person_fraction)
