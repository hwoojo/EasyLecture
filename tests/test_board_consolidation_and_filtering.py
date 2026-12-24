import cv2
import numpy as np

from easylecture.pages import consolidate_camera_pages, strip_board_furniture
from easylecture.scene_recovery import (
    _audience_rail_cutoff,
    _suppress_bottom_audience,
    recover_page_scene,
    register_candidate,
)
from easylecture.vision import Config


def _chalkboard_scene(width=480, height=360, text_lines=('y = x^2 + 1', 'dy/dx = 2x'), shift=(0, 0), zoom=1.0, seed=7, with_rail=True):
    rng = np.random.default_rng(seed)
    canvas = np.full((height * 2, width * 2, 3), 38, np.uint8)
    # Add subtle chalkboard slate grain so SIFT has natural texture.
    noise = rng.integers(-6, 7, size=canvas.shape, dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Draw chalk rail + formulas on the main chalkboard area.
    base_x, base_y = width // 2 + 40, height // 2 + 30
    if with_rail:
        cv2.line(canvas, (base_x - 20, base_y + 180), (base_x + 420, base_y + 180), (190, 190, 190), 4)
    for idx, line in enumerate(text_lines):
        if line:
            cv2.putText(
                canvas, line, (base_x + 20, base_y + 50 + idx * 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 235, 235), 2, cv2.LINE_AA,
            )
    M = np.float32([
        [zoom, 0.0, width / 2 - (base_x + 180 + shift[0]) * zoom],
        [0.0, zoom, height / 2 - (base_y + 90 + shift[1]) * zoom],
    ])
    view = cv2.warpAffine(canvas, M, (width, height), borderMode=cv2.BORDER_REFLECT)
    return view


def test_strip_board_furniture_removes_rails_while_keeping_handwriting():
    mask = np.zeros((240, 320), bool)
    mask[180:183, 10:310] = True  # Horizontal chalk rail (> 1/4 width)
    mask[10:230, 160:163] = True  # Vertical board divider (> 1/4 height)
    cv2.putText(mask.view(np.uint8), 'f(x)=x^2', (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 1, 2)
    cleaned = strip_board_furniture(mask)
    assert not cleaned[180:183, 20:140].any()
    assert not cleaned[20:150, 160:163].any()
    assert cleaned[60:100, 30:150].sum() > 100

    # Line-only synthetic masks preserve content via fallback guard.
    lines_only = np.zeros((180, 320), bool)
    lines_only[60:63, 40:280] = True
    assert np.array_equal(strip_board_furniture(lines_only), lines_only)


def test_register_candidate_sift_handles_large_zoom():
    wide = _chalkboard_scene(zoom=0.85)
    zoomed = _chalkboard_scene(zoom=1.50, shift=(10, -5))
    occ = np.zeros(wide.shape[:2], bool)
    transform = register_candidate(wide, zoomed, occ, occ)
    assert transform is not None
    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
    assert 1.55 <= scale <= 1.95


def test_consolidate_camera_pages_merges_zoomed_views_and_drops_short_transitions(tmp_path):
    frames = []
    specs = [
        ('f0', 0.0, _chalkboard_scene(zoom=0.9), ('y = x^2 + 1', 'dy/dx = 2x')),
        ('f1', 4.0, _chalkboard_scene(zoom=1.45, shift=(12, 0)), ('y = x^2 + 1', 'dy/dx = 2x')),
        ('f2', 8.0, _chalkboard_scene(zoom=0.5, shift=(-40, 20)), ('y = x^2 + 1',)),  # Short sweep transition
        ('f3', 10.0, _chalkboard_scene(zoom=1.0, text_lines=('Integral dx', 'Area = 4')), ('Integral dx', 'Area = 4')),
    ]
    pages = []
    board = np.ones((360, 480), np.uint8) * 255
    for idx, (fid, t, img, _) in enumerate(specs):
        fname = f'{fid}.png'
        cv2.imwrite(str(tmp_path / fname), img)
        frames.append(dict(id=fid, time=t, image=fname, width=480, height=360))
        ink = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) > 130).astype(np.uint8) * 255
        bname, tname = f'p{idx:05d}.board.png', f'p{idx:05d}.target.png'
        cv2.imwrite(str(tmp_path / bname), board)
        cv2.imwrite(str(tmp_path / tname), ink)
        pages.append(dict(
            id=f'p{idx:05d}',
            scene=idx,
            start=t,
            end=t + (1.5 if idx == 2 else 6.0),
            source_frame_ids=[fid],
            selected_frame_id=fid,
            content_equivalent_candidate_ids=[fid],
            boundary_reason='end_of_video' if idx == 3 else 'camera_or_scene_change',
            analysis_board_mask=bname,
            terminal_ink_mask=tname,
        ))
    cons = consolidate_camera_pages(tmp_path, tmp_path, pages, frames, Config())
    assert len(cons) == 2
    assert cons[0]['consolidated_source_pages'] == ['p00000', 'p00001']
    assert cons[1]['consolidated_source_pages'] == ['p00003']

    # Fixed-camera pages without camera_or_scene_change boundaries remain intact.
    fixed_pages = [dict(p, boundary_reason='confirmed_erasure_or_revision' if i < 3 else 'end_of_video') for i, p in enumerate(pages)]
    assert len(consolidate_camera_pages(tmp_path, tmp_path, fixed_pages, frames, Config())) == 4


def test_audience_and_rail_exclusion_passes_clear_board_and_returns_native_reselection(tmp_path):
    img0 = _chalkboard_scene(text_lines=('a^2 + b^2 = c^2', 'E = mc^2'))
    img1 = _chalkboard_scene(shift=(14, 0), text_lines=('a^2 + b^2 = c^2', 'E = mc^2'))
    cv2.imwrite(str(tmp_path / 'f0.png'), img0)
    cv2.imwrite(str(tmp_path / 'f1.png'), img1)

    h, w = img0.shape[:2]
    gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
    t_ink = gray0 > 130
    board = np.ones((h, w), bool)
    blank = np.where(t_ink, -1.0, 2.0).astype(np.float32)
    positive = np.where(t_ink, 2.0, -1.0).astype(np.float32)
    cv2.imwrite(str(tmp_path / 'p0.board.png'), board.astype(np.uint8) * 255)
    cv2.imwrite(str(tmp_path / 'p0.target.png'), t_ink.astype(np.uint8) * 255)
    np.savez(tmp_path / 'p0.evidence.npz', last_blank_seconds=blank, last_positive_seconds=positive)

    # Audience heads seated at the bottom + lecturer occluding text in f0, clear in f1.
    audience = np.zeros((h, w), bool)
    audience[285:360, 40:120] = True
    audience[295:360, 260:350] = True
    lecturer = np.zeros((h, w), bool)
    lecturer[40:320, 140:250] = True

    sup = _suppress_bottom_audience(audience | lecturer, strip_board_furniture(t_ink))
    assert not sup[285:360, 40:120].any()
    assert sup[40:280, 140:250].any()
    cut_y = _audience_rail_cutoff(t_ink, audience)
    assert cut_y is not None and cut_y < 290

    frames = {
        'f0': dict(id='f0', time=0.0, image='f0.png'),
        'f1': dict(id='f1', time=1.0, image='f1.png'),
    }
    page = dict(
        id='p00000',
        selected_frame_id='f0',
        source_frame_ids=['f0', 'f1'],
        analysis_board_mask='p0.board.png',
        terminal_ink_mask='p0.target.png',
        terminal_absence_evidence='p0.evidence.npz',
    )
    out = tmp_path / 'out'
    out.mkdir()
    masks = iter([audience | lecturer, audience])
    res = recover_page_scene(
        tmp_path, out, page, frames, Config(), lambda _im: next(masks),
        feature_observation=lambda _fid, im: dict(ink=cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 130),
    )
    assert res['scene_recovery_status'] == 'reselected'
    assert res['verification_status'] == 'passed'
    assert res['selected_scene_id'] == 'f1'
    assert np.array_equal(cv2.imread(str(tmp_path / res['image'])), img1)


def test_person_aware_consolidation_drops_empty_and_prefers_clear_duplicate(tmp_path):
    img_clear = _chalkboard_scene(
        text_lines=('f(x) = x^3 + 2x', 'df/dx = 3x^2 + 2', 'd2f/dx2 = 6x', 'Slope at x=1 is 5'),
        seed=11, with_rail=False,
    )
    img_occ = img_clear.copy()
    # Add a bright lecturer silhouette on the right edge (still leaving enough strokes on left).
    cv2.rectangle(img_occ, (340, 80), (440, 340), (210, 210, 210), -1)
    img_empty = _chalkboard_scene(text_lines=('',), seed=12, with_rail=False)
    img_other = _chalkboard_scene(
        text_lines=('Integral x dx', 'Area = 0.5 x^2', 'Limits a to b', 'Result = F(b)-F(a)'),
        seed=13, with_rail=False,
    )

    board = np.zeros((360, 480), np.uint8)
    board[100:290, 20:460] = 255
    specs = [
        ('f0', 0.0, 10.0, img_occ, True),
        ('f1', 10.0, 20.0, img_other, False),
        ('f2', 20.0, 30.0, img_clear, False),   # Wide-window duplicate of f0 without occlusion
        ('f3', 30.0, 40.0, img_empty, False),   # Blank board should be dropped
    ]
    frames, pages = [], []
    mask_map = {}
    for idx, (fid, start, end, im, has_person) in enumerate(specs):
        fname = f'{fid}.png'
        cv2.imwrite(str(tmp_path / fname), im)
        frames.append(dict(id=fid, time=start, image=fname, width=480, height=360))
        pm = np.zeros((360, 480), bool)
        if has_person:
            pm[75:350, 335:445] = True
        mask_map[im.tobytes()] = pm
        bname, tname = f'p{idx:05d}.board.png', f'p{idx:05d}.target.png'
        cv2.imwrite(str(tmp_path / bname), board)
        ink = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 130).astype(np.uint8) * 255
        cv2.imwrite(str(tmp_path / tname), ink)
        pages.append(dict(
            id=f'p{idx:05d}', scene=idx, start=start, end=end,
            source_frame_ids=[fid], selected_frame_id=fid,
            content_equivalent_candidate_ids=[fid],
            boundary_reason='end_of_video' if idx == 3 else 'camera_or_scene_change',
            analysis_board_mask=bname, terminal_ink_mask=tname,
        ))
    cons = consolidate_camera_pages(
        tmp_path, tmp_path, pages, frames, Config(),
        person_detector=lambda im: mask_map[im.tobytes()],
    )
    assert len(cons) == 2
    assert {c['selected_frame_id'] for c in cons} == {'f1', 'f2'}


def test_negligible_border_unknown_upgrades_partial_composition_to_passed(tmp_path, monkeypatch):
    import easylecture.scene_recovery as recovery

    base = _chalkboard_scene(text_lines=('a^2 + b^2 = c^2', 'E = mc^2', 'F = ma'))
    h, w = base.shape[:2]
    ink = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY) > 130
    # f0 is occluded over left writing + tiny 4x4 blank corner speck [345:355, 100:104].
    # Donors f1, f2 witness left writing cleanly while occluding right writing and the tiny blank speck.
    d0 = base.copy()
    p0 = np.zeros((h, w), bool); p0[110:260, 40:180] = True; p0[345:355, 100:104] = True
    d0[p0] = 20
    d1 = base.copy()
    p1 = np.zeros((h, w), bool); p1[110:260, 260:380] = True; p1[345:355, 100:104] = True
    d1[p1] = 20
    d2 = d1.copy()
    p2 = p1.copy()

    board = np.ones((h, w), np.uint8) * 255
    cv2.imwrite(str(tmp_path / 'f0.png'), d0)
    cv2.imwrite(str(tmp_path / 'f1.png'), d1)
    cv2.imwrite(str(tmp_path / 'f2.png'), d2)
    cv2.imwrite(str(tmp_path / 'p0.board.png'), board)
    cv2.imwrite(str(tmp_path / 'p0.target.png'), ink.astype(np.uint8) * 255)
    blank = np.where(ink, -1.0, 2.0).astype(np.float32)
    pos = np.where(ink, 2.0, -1.0).astype(np.float32)
    np.savez(tmp_path / 'p0.evidence.npz', last_blank_seconds=blank, last_positive_seconds=pos)
    frames = {
        'f0': dict(id='f0', time=0.0, image='f0.png'),
        'f1': dict(id='f1', time=3.0, image='f1.png'),
        'f2': dict(id='f2', time=4.0, image='f2.png'),
    }
    page = dict(
        id='p00000', selected_frame_id='f0', source_frame_ids=['f0', 'f1', 'f2'],
        analysis_board_mask='p0.board.png', terminal_ink_mask='p0.target.png',
        terminal_absence_evidence='p0.evidence.npz',
    )
    out = tmp_path / 'out'; out.mkdir()
    masks = iter([p0, p1, p2])
    monkeypatch.setattr(recovery, 'register_candidate', lambda *args: np.eye(2, 3, dtype=np.float32))
    res = recover_page_scene(
        tmp_path, out, page, frames, Config(), lambda _im: next(masks),
        feature_observation=lambda _fid, im: dict(ink=cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) > 130),
    )
    assert res['scene_recovery_status'] == 'composited'
    assert res['verification_status'] == 'passed'
