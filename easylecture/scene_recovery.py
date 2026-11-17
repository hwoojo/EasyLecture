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
        }
        _THREAD_LOCAL.register_orb_state = state
    return state


def _register_orb_features(image, occlusion):
    state = _register_orb_state()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_digest = hashlib.blake2b(np.ascontiguousarray(gray), digest_size=16).digest()
    occ_u8 = np.ascontiguousarray(occlusion, dtype=np.uint8)
    mask_digest = hashlib.blake2b(occ_u8, digest_size=16).digest()
    cache_key = (gray_digest, mask_digest, gray.shape)
    cache = state["cache"]
    cached = cache.get(cache_key)
    if cached is not None:
        cache.move_to_end(cache_key)
        return cached
    keypoints, descriptors = state["detector"].detectAndCompute(gray, (~occlusion).astype("uint8") * 255)
    pts = np.float32([kp.pt for kp in keypoints]) if keypoints else np.empty((0, 2), dtype=np.float32)
    value = (pts, descriptors)
    cache[cache_key] = value
    if len(cache) > _ORB_CACHE_LIMIT:
        cache.popitem(last=False)
    return value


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
    clean=[f for f in accepted if np.all(visible(f)[board]) and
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

def register_candidate(base, donor, base_occlusion, donor_occlusion):
    """Estimate a donor sampling transform from distributed visible board features.

    Returns base-to-donor affine geometry, for WARP_INVERSE_MAP, or None. A
    moving lecturer must not define the camera transform.
    """
    pts_a, da = _register_orb_features(base, base_occlusion)
    pts_b, db = _register_orb_features(donor, donor_occlusion)
    if da is None or db is None:return None
    pairs=_register_orb_state()["matcher"].knnMatch(da,db,k=2)
    matches=[p[0] for p in pairs if len(p)==2 and p[0].distance<.72*p[1].distance]
    if len(matches)<8:return None
    pa = pts_a[[m.queryIdx for m in matches]]
    pb = pts_b[[m.trainIdx for m in matches]]
    transform,inliers=cv2.estimateAffinePartial2D(pa,pb,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=2000)
    if transform is None:return None
    good=inliers.ravel().astype(bool)
    if good.sum()<8 or good.mean()<.5:return None
    spread=np.ptp(pa[good],axis=0)/[base.shape[1],base.shape[0]]
    if spread[0]<.2 or spread[1]<.15:return None
    scale=float(np.hypot(*transform[:,0]));angle=float(np.degrees(np.arctan2(transform[1,0],transform[0,0])))
    if abs(scale-1)>.01 or abs(angle)>.5:return None
    projected = cv2.transform(pa[good, None, :], transform)[:, 0, :]
    residual = np.linalg.norm(projected - pb[good], axis=1)
    if np.percentile(residual, 90) > 1.5:
        return None
    # Camera translation is valid when the board still overlaps and distributed
    # correspondences agree. A fixed pixel displacement rejects ordinary pans.
    valid = cv2.warpAffine(np.ones(base.shape[:2], np.uint8), transform,
        (base.shape[1], base.shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    if valid.mean() < .6:
        return None
    return transform.astype('float32')


def spread_frame_candidates(ids, frames, selected_time, limit):
    """Bound inference while retaining nearby and temporally diverse sources."""
    if limit <= 0:
        return []
    ids = list(dict.fromkeys(fid for fid in ids if fid in frames))
    nearby = sorted(ids, key=lambda fid: (abs(frames[fid]['time'] - selected_time), fid))
    if len(ids) <= limit:
        return nearby
    close_count = (limit + 1) // 2
    chronological = sorted(ids, key=lambda fid: (frames[fid]['time'], fid))
    positions = np.linspace(0, len(chronological)-1, limit-close_count, dtype=int)
    chosen = list(dict.fromkeys(nearby[:close_count] + [chronological[index] for index in positions]))
    chosen.extend(fid for fid in nearby if fid not in chosen)
    return chosen[:limit]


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
    ordered = sorted(neighbor_pages, key=lambda item: (item['start'], item['end'], item['id']))
    index = next((i for i, item in enumerate(ordered) if item['id'] == page['id']), None)
    if temporal and index is not None:
        neighbors = ordered[max(0, index-1):index] + ordered[index+1:index+2]
        for neighbor in neighbors:
            for fid in neighbor['source_frame_ids']:
                if fid in frames and fid not in origins:
                    external.append(fid)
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
    return chosen, origins


def adjacent_source_validity(ink, last_blank, last_positive):
    """An adjacent interval may support regions with known current-page content."""
    near_ink = cv2.dilate(ink.astype('uint8'), np.ones((7, 7), np.uint8)).astype(bool)
    known = (last_blank >= 0) | (last_positive >= 0)
    current_blank = (last_blank >= 0) & (last_blank >= last_positive)
    current_ink = (last_positive >= 0) & (last_positive > last_blank)
    return known & ~(current_blank & ink) & ~(current_ink & ~near_ink)


def recover_page_scene(root, folder, page, frames, config, detector, max_candidates=20, feature_observation=None, neighbor_pages=()):
    """Application adapter: search within the page, register, then compose."""
    from .storage import write
    selected_id=page['selected_frame_id'];selected=frames[selected_id]
    temporal = page.get('terminal_absence_evidence') and page.get('terminal_ink_mask')
    barriers = page.get('writing_loss_barriers', [])
    ids, origins = scene_candidates(page, frames, neighbor_pages, max_candidates)
    packed=[];transforms={};rejected=[]
    board = None
    selected_person_pixels = 0
    attempted = 0
    last_blank = last_positive = terminal_ink = None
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
        detected = np.asarray(detector(image), dtype=bool)
        if detected.shape != image.shape[:2]:
            raise ValueError('Person mask must match the source frame')
        person = cv2.dilate(detected.astype('uint8'), _K9).astype(bool)
        if fid == selected_id:
            selected_person_pixels = int((person & board).sum())
            if not selected_person_pixels:
                valid = np.ones((h, w), bool)
                packed.append(dict(id=fid, image=image, person=person, ink=np.zeros((h, w), bool),
                                   valid=valid, external=False, page_id=origins[fid], comparison_valid=valid))
                transforms[fid] = np.eye(2, 3, dtype='float32').tolist()
                break
        features = feature_observation(fid, image) if feature_observation is not None else None
        ink = features['ink'] if features is not None else _measure_ink_for_frame(image, config)
        valid=np.ones((h,w),bool)
        transform=np.eye(2,3,dtype='float32')
        if packed:
            if image.shape!=packed[0]['image'].shape:rejected.append(fid);continue
            transform=register_candidate(packed[0]['image'],image,packed[0]['person'],person)
            if transform is None:rejected.append(fid);continue
            image=cv2.warpAffine(image,transform,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            def warp_mask(mask,border=0):
                return cv2.warpAffine(mask.astype('uint8'),transform,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderValue=border).astype(bool)
            person=warp_mask(person,1);ink=warp_mask(ink);valid=warp_mask(valid)
        external = origins[fid] != page['id']
        comparison_valid = valid.copy() if external else valid
        if temporal and fid != selected_id:
            valid &= temporal_source_validity(ink, frames[fid]['time'], last_blank, last_positive)
            if external:
                valid &= adjacent_source_validity(ink, last_blank, last_positive)
        packed.append(dict(id=fid,image=image,person=person,ink=ink,valid=valid,
                           external=external, page_id=origins[fid], comparison_valid=comparison_valid))
        transforms[fid]=transform.tolist()
        if fid != selected_id and not (person & board).any():
            candidate_result = recover_scene(packed, selected_id, board, terminal_ink=terminal_ink,
                                             allow_composition=False)
            if candidate_result is not None and candidate_result['status'] == 'reselected':
                break
    result=recover_scene(packed,selected_id,board,terminal_ink=terminal_ink)
    output=result['image'];unknown=result['unresolved']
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
        rule='current and adjacent page observations with shared-writing checks, temporal region validity, connected witnessed source regions',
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
            selected_passed=selected_person_pixels == 0, attempted_frames=attempted,
            candidate_limit=max_candidates, unresolved=bool(unknown.any()),
            rule='person overlap with inferred board region requires equivalent-frame search, then witnessed composition'),
        quality_flags=['incomplete_board_person_occlusion'] if unknown.any() else [],
        linked_page_ids=sorted({f['page_id'] for i, f in enumerate(packed) if f['external']
            and (np.any(result['provenance'] == i) or np.any(result['witnesses'] == i))}),
        composed_regions=len(result['regions']),
        coverage=float((board&~unknown).sum()/board.sum()),coverage_basis='configured_board_roi_observed_fraction',lost_visible_ink_pixels=0)
