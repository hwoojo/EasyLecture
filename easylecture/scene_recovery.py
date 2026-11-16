"""Re-search registered same-state frames, then compose observed board pixels.

The caller must isolate one writing state and register images to the selected
frame. Person masks include a safety margin. No unobserved pixels are filled.
"""
import cv2
import numpy as np


def recover_scene(frames, selected_id, board_mask, *, minimum_overlap=.1,
                  maximum_ink_disagreement=.08, max_blank_difference=25,
                  witness_tolerance=18, terminal_ink=None):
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
    # Repeatedly observed strokes must not be replaced by blank earlier frames.
    votes=sum((near(np.asarray(f['ink'],bool)) & visible(f)).astype('uint16') for f in frames)
    expected=votes>=2
    if terminal_ink is not None:
        target = np.asarray(terminal_ink, dtype=bool)
        if target.shape != shape:
            raise ValueError('Terminal writing must match the selected board geometry')
        expected |= near(target)
    accepted=[selected];rejected=[]
    a_visible=visible(selected)
    for f in frames:
        if f is selected: continue
        common=a_visible & visible(f)
        a_ink=np.asarray(selected['ink'],bool);b_ink=np.asarray(f['ink'],bool)
        content=common & (a_ink|b_ink)
        disagreement=common & ((a_ink & ~near(b_ink)) | (b_ink & ~near(a_ink)))
        blank=common & ~near(a_ink|b_ink)
        # No overlap means there is no evidence of content or photometric compatibility.
        reason=None
        if common.sum()<board.sum()*minimum_overlap or not blank.any():reason='insufficient_common_visible_board'
        elif disagreement.sum()/max(1,content.sum())>maximum_ink_disagreement:reason='different_visible_writing'
        elif np.percentile(np.abs(base.astype('float32')-f['image'].astype('float32'))[blank],75)>max_blank_difference:reason='incompatible_lighting_or_alignment'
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
    # Seek a single complete observed board before attempting synthesis.
    clean=[f for f in accepted if np.all(visible(f)[board]) and
           (f is selected or not np.any(expected & ~near(np.asarray(f['ink'],bool))))]
    if clean:
        chosen=selected if any(f is selected for f in clean) else clean[0]
        return dict(image=chosen['image'].copy(),status='original' if chosen is selected else 'reselected',
                    selected_frame_id=chosen['id'],source_ids=[chosen['id']],
                    provenance=np.full(shape,next(i for i,f in enumerate(frames) if f is chosen),np.int32),witnesses=np.full(shape,-1,np.int32),unresolved=np.zeros(shape,bool),rejected=rejected)
    output=base.copy();unresolved=board & ~a_visible
    witnesses=np.full(shape,-1,np.int32)
    provenance=np.full(shape,-1,np.int32);provenance[a_visible]=next(i for i,f in enumerate(frames) if f is selected)
    witness_bounds = {}
    for donor in accepted[1:]:
        available=unresolved&visible(donor)
        available &= ~expected | near(np.asarray(donor['ink'],bool))
        # Two distinct observations must agree before a hidden pixel is copied.
        for witness in accepted:
            if not available.any():
                break
            if witness is donor or witness is selected:continue
            if witness['id'] not in witness_bounds:
                neighborhood = np.ones((3, 3), np.uint8)
                low = cv2.erode(witness['image'], neighborhood).astype('int16') - witness_tolerance
                high = cv2.dilate(witness['image'], neighborhood).astype('int16') + witness_tolerance
                witness_bounds[witness['id']] = (low, high)
            low, high = witness_bounds[witness['id']]
            # A one-pixel residual alignment error must not punch holes through
            # a stroke that both observations expose. Copy the original donor.
            agreement = ((donor['image'] >= low) & (donor['image'] <= high)).all(axis=2)
            take=available&visible(witness)&agreement
            output[take]=donor['image'][take]
            provenance[take]=next(i for i,f in enumerate(frames) if f is donor)
            witnesses[take]=next(i for i,f in enumerate(frames) if f is witness)
            unresolved[take]=False;available[take]=False
    copied=(provenance>=0)&~a_visible&board
    return dict(image=output,status=('partial' if unresolved.any() else 'composited') if copied.any() else 'unresolved',
                selected_frame_id=selected_id,source_ids=[f['id'] for i,f in enumerate(frames) if np.any(provenance==i)],
                provenance=provenance,witnesses=witnesses,unresolved=unresolved,rejected=rejected)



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
    detector=cv2.ORB_create(nfeatures=2500,fastThreshold=4,edgeThreshold=8,patchSize=21)
    a=cv2.cvtColor(base,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(donor,cv2.COLOR_BGR2GRAY)
    ka,da=detector.detectAndCompute(a,(~base_occlusion).astype('uint8')*255)
    kb,db=detector.detectAndCompute(b,(~donor_occlusion).astype('uint8')*255)
    if da is None or db is None:return None
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    matches=[p[0] for p in pairs if len(p)==2 and p[0].distance<.72*p[1].distance]
    if len(matches)<8:return None
    pa=np.float32([ka[m.queryIdx].pt for m in matches]);pb=np.float32([kb[m.trainIdx].pt for m in matches])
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


def recover_page_scene(root, folder, page, frames, config, detector, max_candidates=16, feature_observation=None):
    """Application adapter: search within the page, register, then compose."""
    from .storage import write
    from .vision import measure_features
    selected_id=page['selected_frame_id'];selected=frames[selected_id]
    ids=[fid for fid in page['source_frame_ids'] if fid in frames]
    barriers=page.get('writing_loss_barriers',[])
    temporal = page.get('terminal_absence_evidence') and page.get('terminal_ink_mask')
    if not temporal:
        ids=[fid for fid in ids if not any(min(frames[fid]['time'],selected['time'])<t<=max(frames[fid]['time'],selected['time']) for t in barriers)]
    ids=sorted(set(ids),key=lambda fid:abs(frames[fid]['time']-selected['time']))
    if len(ids)>max_candidates:
        chronological=sorted(ids,key=lambda fid:frames[fid]['time'])
        ids=list(dict.fromkeys(ids[:max_candidates//2]+[chronological[i] for i in np.linspace(0,len(chronological)-1,max_candidates//2,dtype=int)]))
    ids=[selected_id]+[fid for fid in ids if fid!=selected_id]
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
        features = feature_observation(fid, image) if feature_observation is not None else None
        if features is None:
            features = measure_features(image, config.board)
        detected = np.asarray(detector(image), dtype=bool)
        if detected.shape != image.shape[:2]:
            raise ValueError('Person mask must match the source frame')
        person = cv2.dilate(detected.astype('uint8'), np.ones((9,9),np.uint8)).astype(bool)
        ink=features['ink'];valid=np.ones((h,w),bool)
        transform=np.eye(2,3,dtype='float32')
        if packed:
            if image.shape!=packed[0]['image'].shape:rejected.append(fid);continue
            transform=register_candidate(packed[0]['image'],image,packed[0]['person'],person)
            if transform is None:rejected.append(fid);continue
            image=cv2.warpAffine(image,transform,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            def warp_mask(mask,border=0):
                return cv2.warpAffine(mask.astype('uint8'),transform,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderValue=border).astype(bool)
            person=warp_mask(person,1);ink=warp_mask(ink);valid=warp_mask(valid)
        if temporal and fid != selected_id:
            valid &= temporal_source_validity(ink, frames[fid]['time'], last_blank, last_positive)
        packed.append(dict(id=fid,image=image,person=person,ink=ink,valid=valid));transforms[fid]=transform.tolist()
        if fid == selected_id:
            selected_person_pixels = int((person & board).sum())
            if not selected_person_pixels:
                break
        elif not (person & board).any():
            candidate_result = recover_scene(packed, selected_id, board, terminal_ink=terminal_ink)
            if candidate_result['status'] == 'reselected':
                break
    result=recover_scene(packed,selected_id,board,terminal_ink=terminal_ink)
    output=result['image'];unknown=result['unresolved']
    image_path=folder/(page['id']+'.scene.png')
    original_path=folder/(page['id']+'.retained.png');cv2.imwrite(str(original_path),packed[0]['image'])
    cv2.imwrite(str(image_path), output)
    unresolved_path=folder/(page['id']+'.unknown.png');cv2.imwrite(str(unresolved_path),unknown.astype('uint8')*255)
    maps=folder/(page['id']+'.scene-sources.npz')
    np.savez_compressed(maps,source=result['provenance'],witness=result['witnesses'])
    provenance=folder/(page['id']+'.scene-provenance.json')
    write(provenance,dict(source_index=[f['id'] for f in packed],transforms=transforms,
        maps=maps.relative_to(root).as_posix(),alignment_rejected=rejected,content_rejected=result['rejected'],
        rule='same-page observations, per-region terminal absence/positive evidence when available, two agreeing witnesses for hidden pixels',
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
        coverage=float((board&~unknown).sum()/board.sum()),coverage_basis='configured_board_roi_observed_fraction',lost_visible_ink_pixels=0)
