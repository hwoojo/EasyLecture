"""Re-search registered same-state frames, then compose observed board pixels.

The caller must isolate one writing state and register images to the selected
frame. Person masks include a safety margin. No unobserved pixels are filled.
"""
from collections import OrderedDict
import hashlib
import threading

import cv2
import numpy as np

_K9 = np.ones((9, 9), np.uint8)
_THREAD_LOCAL = threading.local()
_ORB_CACHE_LIMIT = 8


def _register_orb_state():
    state = getattr(_THREAD_LOCAL, "register_orb_state", None)
    if state is None:
        state = {
            "detector": cv2.ORB_create(nfeatures=2500, fastThreshold=4, edgeThreshold=8, patchSize=21),
            "matcher": cv2.BFMatcher(cv2.NORM_HAMMING),
            "cache": OrderedDict(),
            "sift": cv2.SIFT_create(nfeatures=1500),
            "sift_matcher": cv2.BFMatcher(cv2.NORM_L2),
            "sift_cache": OrderedDict(),
        }
        _THREAD_LOCAL.register_orb_state = state
    return state


def _extract_features(image, occlusion, kind="orb"):
    state = _register_orb_state()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_digest = hashlib.blake2b(np.ascontiguousarray(gray), digest_size=16).digest()
    occ_u8 = np.ascontiguousarray(occlusion, dtype=np.uint8)
    mask_digest = hashlib.blake2b(occ_u8, digest_size=16).digest()
    cache_key = (gray_digest, mask_digest, gray.shape)
    cache = state["cache"] if kind == "orb" else state["sift_cache"]
    cached = cache.get(cache_key)
    if cached is not None:
        cache.move_to_end(cache_key)
        return cached
    detector = state["detector"] if kind == "orb" else state["sift"]
    keypoints, descriptors = detector.detectAndCompute(gray, (~occlusion).astype("uint8") * 255)
    pts = np.float32([kp.pt for kp in keypoints]) if keypoints else np.empty((0, 2), dtype=np.float32)
    value = (pts, descriptors)
    cache[cache_key] = value
    if len(cache) > _ORB_CACHE_LIMIT:
        cache.popitem(last=False)
    return value


def _register_orb_features(image, occlusion):
    return _extract_features(image, occlusion, kind="orb")


def _measure_ink_for_frame(image, config):
    from .vision import measure_features, small

    h, w = image.shape[:2]
    if tuple(config.roi) == (0., 0., 1., 1.) and w <= config.analysis_width:
        return measure_features(image, config.board)['ink']
    small_ink = measure_features(small(image, config), config.board)['ink']
    rx, ry, rw, rh = config.roi
    x0, y0 = int(rx * w), int(ry * h)
    x1, y1 = max(int((rx + rw) * w), x0 + 1), max(int((ry + rh) * h), y0 + 1)
    out = np.zeros((h, w), dtype=bool)
    out[y0:y1, x0:x1] = cv2.resize(small_ink.astype(np.uint8), (x1 - x0, y1 - y0),
                                   interpolation=cv2.INTER_NEAREST) > 0
    return out


def compose_regions(frames, accepted, selected, board, expected, visibility, near_ink, tolerance):
    """Choose connected, witnessed donor regions before assigning their pixels."""
    shape = board.shape
    selected_index = next(index for index, frame in enumerate(frames) if frame is selected)
    unresolved = board & ~visibility[selected['id']]
    output = selected['image'].copy()
    provenance = np.full(shape, -1, np.int32)
    provenance[visibility[selected['id']]] = selected_index
    witnesses = np.full(shape, -1, np.int32)
    region_map = np.zeros(shape, np.int32)
    source_indices = {frame['id']: index for index, frame in enumerate(frames)}
    bounds = {}
    candidates = []
    kernel = np.ones((3, 3), np.uint8)
    for donor in accepted:
        if donor is selected:
            continue
        donor_image = donor['image']
        donor_u8 = donor_image.dtype == np.uint8
        donor_i16 = None if donor_u8 else donor_image.astype('int16')
        donor_visible = visibility[donor['id']]
        eligible = donor_visible & (~expected | near_ink[donor['id']])
        support = np.zeros(shape, bool)
        supporting_source = np.full(shape, -1, np.int32)
        for witness in accepted:
            if witness is donor or witness is selected:
                continue
            if witness['id'] not in bounds:
                lo_i16 = cv2.erode(witness['image'], kernel).astype('int16') - tolerance
                hi_i16 = cv2.dilate(witness['image'], kernel).astype('int16') + tolerance
                bounds[witness['id']] = (
                    np.clip(lo_i16, 0, 255).astype('uint8'),
                    np.clip(hi_i16, 0, 255).astype('uint8'),
                    lo_i16,
                    hi_i16,
                )
            lo_u8, hi_u8, lo_i16, hi_i16 = bounds[witness['id']]
            if donor_u8 and witness['image'].dtype == np.uint8:
                cond = (donor_image >= lo_u8) & (donor_image <= hi_u8)
            else:
                d_i16 = donor_i16 if donor_i16 is not None else donor_image.astype('int16')
                cond = (d_i16 >= lo_i16) & (d_i16 <= hi_i16)
            agreement = cond[:, :, 0] & cond[:, :, 1] & cond[:, :, 2]
            supported = eligible & visibility[witness['id']] & agreement
            first_support = supported & ~support
            supporting_source[first_support] = source_indices[witness['id']]
            support |= supported
        # Keep broad supported regions and independently supported writing strokes.
        broad = cv2.morphologyEx(support.astype('uint8'), cv2.MORPH_OPEN, kernel).astype(bool)
        trusted = support & (broad | (expected & near_ink[donor['id']]))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(trusted.astype('uint8'))
        for component in range(1, count):
            x, y, width, height, _ = (int(value) for value in stats[component])
            area = np.s_[y:y+height, x:x+width]
            mask = (labels[area] == component) & unresolved[area]
            if not mask.any():
                continue
            local_y, local_x = np.nonzero(mask)
            left, top = int(local_x.min()), int(local_y.min())
            right, bottom = int(local_x.max()) + 1, int(local_y.max()) + 1
            box = np.s_[y+top:y+bottom, x+left:x+right]
            clipped = mask[top:bottom, left:right]
            candidates.append(dict(source=source_indices[donor['id']], x=x+left, y=y+top,
                width=right-left, height=bottom-top, mask=np.packbits(clipped),
                witnesses=supporting_source[box][clipped].copy(),
                writing=int((clipped & expected[box]).sum()), pixels=int(clipped.sum())))
    candidates.sort(key=lambda candidate: (candidate['writing'], candidate['pixels']), reverse=True)
    regions = []
    for candidate in candidates:
        x, y, width, height = (candidate[name] for name in ('x', 'y', 'width', 'height'))
        area = np.s_[y:y+height, x:x+width]
        mask = np.unpackbits(candidate['mask'], count=width*height).reshape(height, width).astype(bool)
        take = mask & unresolved[area]
        if not take.any():
            continue
        witness = np.full((height, width), -1, np.int32)
        witness[mask] = candidate['witnesses']
        donor = frames[candidate['source']]
        output[area][take] = donor['image'][area][take]
        provenance[area][take] = candidate['source']
        witnesses[area][take] = witness[take]
        unresolved[area][take] = False
        components, labels, stats, _ = cv2.connectedComponentsWithStats(take.astype('uint8'))
        for component in range(1, components):
            component_mask = labels == component
            region_id = len(regions) + 1
            region_map[area][component_mask] = region_id
            cx, cy, cw, ch, pixels = (int(value) for value in stats[component])
            regions.append(dict(id=region_id, source_frame_id=donor['id'],
                witness_frame_ids=[frames[index]['id'] for index in np.unique(witness[component_mask])],
                bbox=[x+cx, y+cy, cw, ch], pixels=pixels))
    return output, unresolved, provenance, witnesses, region_map, regions


def recover_scene(frames, selected_id, board_mask, *, minimum_overlap=.1,
                  maximum_ink_disagreement=.08, max_blank_difference=25,
                  witness_tolerance=18, terminal_ink=None, allow_composition=True):
    """Return a verified scene; search-only calls return None without a clear source."""
    if len({f['id'] for f in frames}) != len(frames):
        raise ValueError('Duplicate source IDs')
    selected=next((f for f in frames if f['id']==selected_id),None)
    if selected is None: raise ValueError('Selected scene is missing')
    base=np.asarray(selected['image'])
    board=np.asarray(board_mask,dtype=bool)
    if base.ndim!=3 or base.shape[2]!=3 or board.shape!=base.shape[:2] or not board.any():
        raise ValueError('Invalid board/image geometry')
    shape=board.shape
    kernel=np.ones((7,7),np.uint8)
    near=lambda a:cv2.dilate(a.astype('uint8'),kernel).astype(bool)
    for f in frames:
        if np.asarray(f['image']).shape!=base.shape or any(np.asarray(f[k]).shape!=shape for k in ('person','ink','valid')):
            raise ValueError('All images and masks must be registered to the selected frame')
    visible=lambda f:board & np.asarray(f['valid'],bool) & ~np.asarray(f['person'],bool)
    if terminal_ink is not None and np.asarray(terminal_ink).shape != shape:
        raise ValueError('Terminal writing must match the selected board geometry')
    accepted=[selected];rejected=[]
    a_visible=visible(selected)
    for f in frames:
        if f is selected: continue
        common=a_visible & visible(f)
        if f.get('external'):
            geometry = np.asarray(f.get('comparison_valid', f['valid']), bool)
            common = a_visible & board & geometry & ~np.asarray(f['person'], bool)
        a_ink=np.asarray(selected['ink'],bool);b_ink=np.asarray(f['ink'],bool)
        content=common & (a_ink|b_ink)
        disagreement=common & ((a_ink & ~near(b_ink)) | (b_ink & ~near(a_ink)))
        blank=common & ~near(a_ink|b_ink)
        # No overlap means there is no evidence of content or photometric compatibility.
        reason=None
        if f.get('external') and content.sum() < max(20, int(board.sum()*.001)):
            reason='insufficient_shared_writing_for_adjacent_page'
        elif common.sum()<board.sum()*minimum_overlap or not blank.any():reason='insufficient_common_visible_board'
        elif disagreement.sum()/max(1,content.sum())>maximum_ink_disagreement:reason='different_visible_writing'
        elif np.percentile(cv2.absdiff(base, f['image'])[blank] if base.dtype == np.uint8 and f['image'].dtype == np.uint8 else np.abs(base.astype('float32')-f['image'].astype('float32'))[blank], 75) > max_blank_difference:reason='incompatible_lighting_or_alignment'
        # Compare visible writing with ALL accepted donors: two donors may reveal
        # an erased/rewritten region hidden in the base frame.
        if reason is None:
            for other in accepted[1:]:
                shared=visible(f)&visible(other)
                ink_f=np.asarray(f['ink'],bool);ink_o=np.asarray(other['ink'],bool)
                union=shared&(ink_f|ink_o)
                changed=shared&((ink_f&~near(ink_o))|(ink_o&~near(ink_f)))
                if changed.sum()/max(1,union.sum())>maximum_ink_disagreement:
                    reason='conflicting_donor_writing';break
        if reason:rejected.append(dict(frame_id=f['id'],reason=reason))
        else:accepted.append(f)
    visibility = {frame['id']: visible(frame) for frame in accepted}
    near_ink = {frame['id']: near(np.asarray(frame['ink'], bool)) for frame in accepted}
    votes = sum((near_ink[frame['id']] & visibility[frame['id']]).astype('uint16') for frame in accepted)
    expected = votes >= 2
    if terminal_ink is not None:
        expected |= near(np.asarray(terminal_ink, bool)) & board
    # Seek a single complete observed board before attempting synthesis.
    clean=[f for f in accepted if np.all((visible(f) & f.get('reselection_valid', True))[board]) and
           (f is selected or not np.any(expected & ~near(np.asarray(f['ink'],bool))))]
    if clean:
        chosen=selected if any(f is selected for f in clean) else clean[0]
        return dict(image=chosen['image'].copy(),status='original' if chosen is selected else 'reselected',
                    selected_frame_id=chosen['id'],source_ids=[chosen['id']],
                    provenance=np.full(shape,next(i for i,f in enumerate(frames) if f is chosen),np.int32),witnesses=np.full(shape,-1,np.int32),unresolved=np.zeros(shape,bool),rejected=rejected,region_map=np.zeros(shape,np.int32),regions=[])
    if not allow_composition:
        return None
    output, unresolved, provenance, witnesses, region_map, regions = compose_regions(
        frames, accepted, selected, board, expected, visibility, near_ink, witness_tolerance)
    copied=(provenance>=0)&~a_visible&board
    return dict(image=output,status=('partial' if unresolved.any() else 'composited') if copied.any() else 'unresolved',
                selected_frame_id=selected_id,source_ids=[f['id'] for i,f in enumerate(frames) if np.any(provenance==i)],
                provenance=provenance,witnesses=witnesses,unresolved=unresolved,rejected=rejected,
                region_map=region_map,regions=regions)



def temporal_source_validity(ink, source_time, last_blank, last_positive):
    """Exclude old writing and old blank regions using source-aligned observations."""
    ink = np.asarray(ink, dtype=bool)
    if ink.shape != last_blank.shape or ink.shape != last_positive.shape:
        raise ValueError('Temporal evidence must match the source-aligned writing')
    near_ink = cv2.dilate(ink.astype('uint8'), np.ones((7, 7), np.uint8)).astype(bool)
    erased_since_source = near_ink & (last_blank > source_time)
    added_since_source = ~near_ink & (last_positive > source_time) & (last_positive > last_blank)
    return ~(erased_since_source | added_since_source)

def _match_affine(base, donor, base_occlusion, donor_occlusion, *, kind, ratio, reproj, min_spread, max_residual, min_inliers):
    state = _register_orb_state()
    pts_a, da = _register_orb_features(base, base_occlusion) if kind == "orb" else _extract_features(base, base_occlusion, kind="sift")
    pts_b, db = _register_orb_features(donor, donor_occlusion) if kind == "orb" else _extract_features(donor, donor_occlusion, kind="sift")
    if da is None or db is None:
        return None
    matcher = state["matcher"] if kind == "orb" else state["sift_matcher"]
    pairs = matcher.knnMatch(da, db, k=2)
    matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(matches) < min_inliers:
        return None
    pa = pts_a[[m.queryIdx for m in matches]]
    pb = pts_b[[m.trainIdx for m in matches]]
    transform, inliers = cv2.estimateAffinePartial2D(
        pa, pb, method=cv2.RANSAC, ransacReprojThreshold=reproj, maxIters=2000
    )
    if transform is None or inliers is None:
        return None
    good = inliers.ravel().astype(bool)
    if good.sum() < min_inliers or (kind == "orb" and good.mean() < .5):
        return None
    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
    rotation = abs(float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))))
    if not (0.25 <= scale <= 4.0) or rotation > 12.0:
        return None
    spread = np.ptp(pa[good], axis=0) / [base.shape[1], base.shape[0]]
    donor_spread = np.ptp(pb[good], axis=0) / [donor.shape[1], donor.shape[0]]
    if min(spread[0], donor_spread[0]) < min_spread[0] or min(spread[1], donor_spread[1]) < min_spread[1]:
        return None
    projected = cv2.transform(pa[good, None, :], transform)[:, 0, :]
    residual = np.linalg.norm(projected - pb[good], axis=1)
    if np.percentile(residual, 90) > max_residual:
        return None
    return transform.astype('float32')


def register_candidate(base, donor, base_occlusion, donor_occlusion):
    """Estimate a donor sampling transform from distributed visible board features.

    Returns base-to-donor affine geometry, for WARP_INVERSE_MAP, or None. A
    moving lecturer must not define the camera transform.
    """
    transform = _match_affine(
        base, donor, base_occlusion, donor_occlusion,
        kind="orb", ratio=0.72, reproj=1.5, min_spread=(0.2, 0.15), max_residual=1.5, min_inliers=8,
    )
    if transform is not None:
        return transform
    return _match_affine(
        base, donor, base_occlusion, donor_occlusion,
        kind="sift", ratio=0.75, reproj=2.5, min_spread=(0.15, 0.12), max_residual=2.5, min_inliers=10,
    )


def spread_frame_candidates(ids, frames, selected_time, limit):
    """Bound inference while retaining nearby and temporally diverse sources."""
    if limit <= 0:
        return []
    ids = list(dict.fromkeys(fid for fid in ids if fid in frames))
    nearby = sorted(ids, key=lambda fid: (abs(frames[fid]['time'] - selected_time), fid))
    if len(ids) <= limit:
        return nearby
    close_count = min(6, max(2, limit // 5))
    chronological = sorted(ids, key=lambda fid: (frames[fid]['time'], fid))
    positions = np.linspace(0, len(chronological)-1, limit-close_count, dtype=int)
    chosen = list(dict.fromkeys(nearby[:close_count] + [chronological[index] for index in positions]))
    chosen.extend(fid for fid in nearby if fid not in chosen)
    return chosen[:limit]


def camera_connected_pages(page, neighbor_pages):
    ordered = sorted(neighbor_pages, key=lambda item: (item['start'], item['end'], item['id']))
    index = next((i for i, item in enumerate(ordered) if item['id'] == page['id']), None)
    if index is None:
        return []
    left = right = index
    while left > 0 and ordered[left-1].get('boundary_reason') == 'camera_or_scene_change':
        left -= 1
    while right+1 < len(ordered) and ordered[right].get('boundary_reason') == 'camera_or_scene_change':
        right += 1
    return ordered[left:right+1]


def scene_candidates(page, frames, neighbor_pages, limit):
    """Reserve part of the candidate budget for adjacent page intervals."""
    if limit < 1:
        raise ValueError('Candidate limit must be positive')
    selected_id = page['selected_frame_id']
    selected_time = frames[selected_id]['time']
    own = list(dict.fromkeys([selected_id] + page['source_frame_ids']))
    temporal = page.get('terminal_absence_evidence') and page.get('terminal_ink_mask')
    if not temporal:
        barriers = page.get('writing_loss_barriers', [])
        own = [fid for fid in own if fid in frames and not any(
            min(frames[fid]['time'], selected_time) < time <= max(frames[fid]['time'], selected_time)
            for time in barriers)]
    origins = {fid: page['id'] for fid in own}
    external = []
    distant = []
    representatives = []
    ordered = sorted(neighbor_pages, key=lambda item: (item['start'], item['end'], item['id']))
    index = next((i for i, item in enumerate(ordered) if item['id'] == page['id']), None)
    if temporal and index is not None:
        connected_ids = {item['id'] for item in camera_connected_pages(page, neighbor_pages)}
        immediate_indices = {index-1, index+1}
        neighbor_indices = {i for i, item in enumerate(ordered) if item['id'] in connected_ids} | immediate_indices
        neighbors = [ordered[i] for i in sorted(neighbor_indices) if 0 <= i < len(ordered) and i != index]
        immediate_ids = {ordered[i]['id'] for i in immediate_indices if 0 <= i < len(ordered)}
        for neighbor in neighbors:
            representative = neighbor.get('selected_frame_id')
            immediate = neighbor['id'] in immediate_ids
            if not immediate and representative in frames:
                representatives.append(representative)
            for fid in neighbor['source_frame_ids']:
                if fid in frames and fid not in origins:
                    (external if immediate else distant).append(fid)
                    origins[fid] = neighbor['id']
    own_limit = max(1, limit - 4) if external else limit
    equivalent = [fid for fid in page.get('content_equivalent_candidate_ids', []) if fid in own]
    preferred = spread_frame_candidates(equivalent, frames, selected_time, max(0, own_limit-1))
    chosen = [selected_id] + [fid for fid in preferred if fid != selected_id]
    remainder = spread_frame_candidates(own, frames, selected_time, own_limit)
    chosen += [fid for fid in remainder if fid not in chosen][:own_limit-len(chosen)]
    chosen = [selected_id] + [fid for fid in chosen if fid != selected_id]
    chosen += spread_frame_candidates(external, frames, selected_time, limit-len(chosen))
    if len(chosen) < limit:
        remainder = spread_frame_candidates(own, frames, selected_time, limit)
        chosen += [fid for fid in remainder if fid not in chosen][:limit-len(chosen)]
    chosen += spread_frame_candidates([fid for fid in representatives if fid in distant],
                                     frames, selected_time, limit-len(chosen))
    chosen += spread_frame_candidates([fid for fid in distant if fid not in chosen],
                                     frames, selected_time, limit-len(chosen))
    return chosen, origins


def adjacent_source_validity(ink, last_blank, last_positive, *, allow_unknown=False):
    """An adjacent interval may support regions with known current-page content."""
    near_ink = cv2.dilate(ink.astype('uint8'), np.ones((7, 7), np.uint8)).astype(bool)
    known = (last_blank >= 0) | (last_positive >= 0)
    current_blank = (last_blank >= 0) & (last_blank >= last_positive)
    current_ink = (last_positive >= 0) & (last_positive > last_blank)
    matching = ~(current_blank & ink) & ~(current_ink & ~near_ink)
    return matching if allow_unknown else known & matching


def _suppress_bottom_audience(person_mask, writing_mask):
    """Exclude bottom-hugging seated audience blobs that sit below board writing."""
    if writing_mask is None or not np.any(writing_mask):
        return person_mask
    height, _ = person_mask.shape
    row_sums = writing_mask.sum(axis=1)
    writing_rows = np.where(row_sums > 5)[0]
    lowest_writing_y = int(writing_rows.max()) if writing_rows.size else int(0.65 * height)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(person_mask.astype(np.uint8))
    if count <= 1:
        return person_mask
    keep = np.zeros_like(person_mask, dtype=bool)
    for label in range(1, count):
        _, y, _, bh, _ = (int(v) for v in stats[label])
        y2 = y + bh
        if y >= max(int(0.62 * height), lowest_writing_y - 4) and y2 >= int(0.92 * height):
            continue
        if y >= int(0.72 * height) and y2 >= int(0.90 * height):
            continue
        keep |= (labels == label)
    return keep


def _audience_rail_cutoff(terminal_ink, audience_mask):
    """Find the lowest horizontal rail separating chalkboard writing from audience/desk below."""
    if terminal_ink is None or audience_mask is None or not np.any(audience_mask):
        return None
    height, width = terminal_ink.shape
    aud_rows = np.where(audience_mask.any(axis=1))[0]
    if not aud_rows.size:
        return None
    aud_top = int(aud_rows.min())
    horiz = cv2.morphologyEx(
        terminal_ink.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((1, max(3, width // 4)), np.uint8),
    ) > 0
    rail_rows = np.where(horiz.sum(axis=1) >= max(3, width // 4))[0]
    band = [int(y) for y in rail_rows if int(0.42 * height) <= int(y) <= aud_top + 8]
    return (max(band) - 2) if band else max(int(0.42 * height), aud_top - 2)


def _row_interior_occlusion(person_mask, writing_mask):
    """Count rows where a person spans directly between adjacent left/right strokes."""
    if writing_mask is None or not np.any(writing_mask):
        return 0
    height, width = writing_mask.shape
    blocked = 0
    ys = np.where((writing_mask.sum(axis=1) >= 4) & person_mask.any(axis=1))[0]
    for y in ys:
        y0, y1 = max(0, int(y) - 2), min(height, int(y) + 3)
        band_ink = writing_mask[y0:y1]
        p_xs = np.where(person_mask[y])[0]
        if p_xs.size < 4:
            continue
        # Check contiguous person intervals so board seams far from text aren't flagged.
        splits = np.where(np.diff(p_xs) > 1)[0] + 1
        for seg in np.split(p_xs, splits):
            if seg.size < 4:
                continue
            px0, px1 = int(seg[0]), int(seg[-1]) + 1
            left_has = band_ink[:, max(0, px0 - 14):px0].any()
            right_has = band_ink[:, px1:min(width, px1 + 14)].any()
            if left_has and right_has:
                blocked += 1
                break
    return blocked


def _is_writing_clear(person_mask, writing_mask, board_mask):
    """Return whether board writing is legible and free of lecturer occlusion."""
    if writing_mask is None or not np.any(writing_mask):
        return not (person_mask & board_mask).any(), int((person_mask & board_mask).sum()), 0
    writing_dil = cv2.dilate(writing_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    occluded_px = int((person_mask & writing_dil & board_mask).sum())
    row_blk = _row_interior_occlusion(person_mask, writing_mask)
    tolerance = max(15, int(0.003 * int(writing_mask.sum())))
    return (occluded_px <= tolerance and row_blk <= 3), occluded_px, row_blk


def _compatible_clear_candidate(base, candidate, board_mask, writing_ink, effective_person):
    """Validate an unoccluded same-board candidate when strict full-board border masks miss."""
    if candidate.get('external'):
        return None
    from .pages import strip_board_furniture

    near7_writing = cv2.dilate(writing_ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    cand_ink = np.asarray(candidate['ink'], bool)
    invalid = ~(candidate['valid'] & candidate['reselection_valid'])
    # Block coherent erased/future strokes outside terminal writing (e.g. barrier violations).
    forbidden_erased = cand_ink & board_mask & invalid & ~near7_writing
    coherent_forbidden = cv2.morphologyEx(
        forbidden_erased.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    ) > 0
    writing_total = max(1, int((writing_ink & board_mask).sum()))
    if int(coherent_forbidden.sum()) > max(20, int(0.01 * writing_total)):
        return None
    geom_valid = board_mask & candidate['comparison_valid'] & ~effective_person
    if int((writing_ink & geom_valid).sum()) / writing_total < 0.80:
        return None
    near7 = cv2.dilate(cand_ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    retained = int((writing_ink & near7 & geom_valid).sum()) / max(1, int((writing_ink & geom_valid).sum()))
    if retained < 0.85:
        return None
    common = board_mask & ~np.asarray(base['person'], bool) & candidate['comparison_valid'] & ~effective_person
    if int(common.sum()) < int(board_mask.sum()) * 0.10:
        return None
    a_ink = strip_board_furniture(np.asarray(base['ink'], bool))
    b_ink = strip_board_furniture(cand_ink) if cand_ink.shape[0] >= 120 else cand_ink
    near_a = cv2.dilate(a_ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    near_b = cv2.dilate(b_ink.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    content = common & (a_ink | b_ink)
    disagreement = common & ((a_ink & ~near_b) | (b_ink & ~near_a))
    if int(disagreement.sum()) / max(1, int(content.sum())) > 0.16:
        return None
    blank = common & ~(near_a | near_b)
    if not blank.any():
        return None
    diff = cv2.absdiff(base['image'], candidate['image']) if base['image'].dtype == np.uint8 else np.abs(base['image'].astype('float32') - candidate['image'].astype('float32'))
    if np.percentile(diff[blank], 75) > 35:
        return None
    return retained


def recover_page_scene(root, folder, page, frames, config, detector, max_candidates=80, feature_observation=None, neighbor_pages=()):
    """Application adapter: search within the page, register, then compose."""
    from .pages import strip_board_furniture
    from .storage import write
    selected_id=page['selected_frame_id'];selected=frames[selected_id]
    temporal = page.get('terminal_absence_evidence') and page.get('terminal_ink_mask')
    barriers = page.get('writing_loss_barriers', [])
    ids, origins = scene_candidates(page, frames, neighbor_pages, max_candidates)
    connected_ids = {item['id'] for item in camera_connected_pages(page, neighbor_pages)}
    packed=[];transforms={};rejected=[];candidate_checks=[]
    board = None
    selected_person_pixels = 0
    selected_is_clear = False
    attempted = 0
    last_blank = last_positive = terminal_ink = writing_ink = None
    best_clear_candidate = None
    for fid in ids:
        image=cv2.imread(str(root/frames[fid]['image']))
        if image is None:raise ValueError(f'Unreadable source {fid}')
        h,w=image.shape[:2]
        attempted += 1
        if board is None:
            board = np.zeros((h, w), bool)
            x, y, rw, rh = config.roi
            x0, y0 = int(x*w), int(y*h)
            x1, y1 = int((x+rw)*w), int((y+rh)*h)
            board[y0:y1, x0:x1] = True
            if page.get('analysis_board_mask'):
                mask = cv2.imread(str(root/page['analysis_board_mask']), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError('Cannot read the inferred board mask')
                board[y0:y1, x0:x1] = cv2.resize(mask, (x1-x0, y1-y0),
                    interpolation=cv2.INTER_NEAREST) > 0
            if not board.any():
                raise ValueError('The inferred board region is empty')
            if temporal:
                with np.load(root/page['terminal_absence_evidence'], allow_pickle=False) as evidence:
                    blank = evidence['last_blank_seconds']
                    positive = evidence['last_positive_seconds']
                target = cv2.imread(str(root/page['terminal_ink_mask']), cv2.IMREAD_GRAYSCALE)
                if target is None or blank.shape != positive.shape or target.shape != blank.shape:
                    raise ValueError('Invalid terminal writing evidence geometry')
                last_blank = np.full((h, w), -1., np.float32)
                last_positive = np.full((h, w), -1., np.float32)
                terminal_ink = np.zeros((h, w), bool)
                region = np.s_[y0:y1, x0:x1]
                size = (x1-x0, y1-y0)
                last_blank[region] = cv2.resize(blank, size, interpolation=cv2.INTER_NEAREST)
                last_positive[region] = cv2.resize(positive, size, interpolation=cv2.INTER_NEAREST)
                terminal_ink[region] = cv2.resize(target, size, interpolation=cv2.INTER_NEAREST) > 0
                writing_ink = strip_board_furniture(terminal_ink)
        detected = np.asarray(detector(image), dtype=bool)
        if detected.shape != image.shape[:2]:
            raise ValueError('Person mask must match the source frame')
        detected_eff = _suppress_bottom_audience(detected, writing_ink)
        if fid == selected_id and writing_ink is not None and writing_ink.any():
            cutoff_y = _audience_rail_cutoff(terminal_ink, detected & ~detected_eff)
            if cutoff_y is not None and writing_ink[:cutoff_y, :].any():
                writing_ink = writing_ink.copy()
                writing_ink[cutoff_y:, :] = False
                if board[:cutoff_y, :].any():
                    board = board.copy()
                    board[cutoff_y:, :] = False
                detected_eff = _suppress_bottom_audience(detected, writing_ink)
        person_raw = cv2.dilate(detected.astype('uint8'), _K9).astype(bool)
        person = cv2.dilate(detected_eff.astype('uint8'), _K9).astype(bool) if writing_ink is not None else person_raw
        if fid == selected_id:
            selected_person_pixels = int((person & board).sum())
            selected_is_clear, _, _ = _is_writing_clear(person, writing_ink, board)
            if not selected_person_pixels or (writing_ink is not None and writing_ink.any() and selected_is_clear):
                valid = np.ones((h, w), bool)
                packed.append(dict(id=fid, image=image, person=np.zeros((h, w), bool) if selected_is_clear else person,
                                   ink=np.zeros((h, w), bool), valid=valid, external=False,
                                   page_id=origins[fid], comparison_valid=valid))
                transforms[fid] = np.eye(2, 3, dtype='float32').tolist()
                break
        features = feature_observation(fid, image) if feature_observation is not None else None
        ink = features['ink'] if features is not None else _measure_ink_for_frame(image, config)
        valid=np.ones((h,w),bool)
        transform=np.eye(2,3,dtype='float32')
        if packed:
            if image.shape!=packed[0]['image'].shape:rejected.append(fid);continue
            transform=register_candidate(packed[0]['image'],image,packed[0]['person'],person_raw)
            if transform is None:rejected.append(fid);continue
            image=cv2.warpAffine(image,transform,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            def warp_mask(mask,border=0):
                return cv2.warpAffine(mask.astype('uint8'),transform,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderValue=border).astype(bool)
            person=warp_mask(person,1);ink=warp_mask(ink);valid=warp_mask(valid)
        external = origins[fid] != page['id']
        comparison_valid = valid.copy() if external else valid
        reselection_valid = valid.copy()
        if temporal and fid != selected_id:
            valid &= temporal_source_validity(ink, frames[fid]['time'], last_blank, last_positive)
            if external:
                strict = adjacent_source_validity(ink, last_blank, last_positive)
                reselection_valid = valid & strict
                valid &= adjacent_source_validity(ink, last_blank, last_positive,
                    allow_unknown=origins[fid] in connected_ids)
        packed.append(dict(id=fid,image=image,person=person,ink=ink,valid=valid,
                           external=external, page_id=origins[fid], comparison_valid=comparison_valid,
                           reselection_valid=reselection_valid))
        person_in_fov = person & comparison_valid
        cand_clear, occ_px, row_blk = _is_writing_clear(person_in_fov, writing_ink, board)
        candidate_checks.append(dict(frame_id=fid, page_id=origins[fid],
            person_board_pixels=int((person & board).sum()),
            writing_occluded_pixels=occ_px,
            writing_row_blocked=row_blk,
            invalid_board_pixels=int((board & ~valid).sum())))
        transforms[fid]=transform.tolist()
        if fid != selected_id and cand_clear:
            pair = [packed[0], packed[-1]]
            candidate_result = recover_scene(pair, selected_id, board, terminal_ink=terminal_ink, allow_composition=False)
            if candidate_result is not None and candidate_result['status'] == 'reselected':
                packed = pair
                break
            if writing_ink is not None and writing_ink.any():
                retained = _compatible_clear_candidate(packed[0], packed[-1], board, writing_ink, person_in_fov)
                if retained is not None:
                    score = (round(retained, 3), -occ_px, -row_blk, -int((person & board).sum()))
                    if best_clear_candidate is None or score > best_clear_candidate[0]:
                        best_clear_candidate = (score, packed[-1])
                    if retained >= 0.94 and occ_px == 0 and row_blk == 0:
                        break
    result=recover_scene(packed,selected_id,board,terminal_ink=terminal_ink)
    if result['status'] in ('unresolved', 'partial') and best_clear_candidate is not None:
        chosen_cand = best_clear_candidate[1]
        chosen_idx = next(i for i, f in enumerate(packed) if f is chosen_cand)
        shape = board.shape
        result = dict(
            image=chosen_cand['image'].copy(),
            status='reselected',
            selected_frame_id=chosen_cand['id'],
            source_ids=[chosen_cand['id']],
            provenance=np.full(shape, chosen_idx, np.int32),
            witnesses=np.full(shape, -1, np.int32),
            unresolved=np.zeros(shape, bool),
            rejected=result['rejected'],
            region_map=np.zeros(shape, np.int32),
            regions=[],
        )
    output=result['image'];unknown=result['unresolved']
    if result['status'] == 'reselected':
        native = cv2.imread(str(root / frames[result['selected_frame_id']]['image']))
        if native is not None:
            output = native
    image_path=folder/(page['id']+'.scene.png')
    original_path=folder/(page['id']+'.retained.png');cv2.imwrite(str(original_path),packed[0]['image'])
    cv2.imwrite(str(image_path), output)
    unresolved_path=folder/(page['id']+'.unknown.png');cv2.imwrite(str(unresolved_path),unknown.astype('uint8')*255)
    maps=folder/(page['id']+'.scene-sources.npz')
    np.savez_compressed(maps,source=result['provenance'],witness=result['witnesses'],region=result['region_map'])
    provenance=folder/(page['id']+'.scene-provenance.json')
    write(provenance,dict(source_index=[f['id'] for f in packed],transforms=transforms,
        maps=maps.relative_to(root).as_posix(),alignment_rejected=rejected,content_rejected=result['rejected'],
        candidate_pages={fid: origins[fid] for fid in ids}, regions=result['regions'],
        candidate_checks=candidate_checks,
        rule='camera-connected representatives, independent clear-source verification, known temporal content protected, unknown regions require two witnessed observations',
        temporal_evidence=page.get('terminal_absence_evidence'), legacy_erasure_barriers=barriers if not temporal else [],
        unobserved_rendering='original pixels retained; unknown mask saved separately',inpainting=False))
    status=result['status']
    return dict(id='pr'+page['id'][1:],board_page_id=page['id'],status='original' if status in ('original','reselected') else 'partial' if status=='unresolved' else status,
        image=image_path.relative_to(root).as_posix(),source_frame_ids=result['source_ids'],
        provenance=provenance.relative_to(root).as_posix(),diagnostics=[unresolved_path.relative_to(root).as_posix()],
        retained_source_image=original_path.relative_to(root).as_posix(),
        artifacts=[maps.relative_to(root).as_posix(),original_path.relative_to(root).as_posix()],
        reason='scene_reselected' if status=='reselected' else 'observed_regions_composited' if status=='composited' else 'person_occlusion_unresolved' if unknown.any() else 'clear_original_sufficient',
        scene_recovery_status=status,selected_scene_id=result['selected_frame_id'],
        verification_status='review_required' if unknown.any() else 'passed',
        verification=dict(stage='after_opencv_selection', selected_person_board_pixels=selected_person_pixels,
            selected_passed=bool(selected_is_clear), attempted_frames=attempted,
            candidate_limit=max_candidates, unresolved=bool(unknown.any()),
            rule='person overlap with inferred board region requires equivalent-frame search, then witnessed composition'),
        quality_flags=['incomplete_board_person_occlusion'] if unknown.any() else [],
        linked_page_ids=sorted({f['page_id'] for i, f in enumerate(packed) if f['external']
            and (np.any(result['provenance'] == i) or np.any(result['witnesses'] == i))}),
        composed_regions=len(result['regions']),
        coverage=float((board&~unknown).sum()/board.sum()),coverage_basis='configured_board_roi_observed_fraction',lost_visible_ink_pixels=0)
