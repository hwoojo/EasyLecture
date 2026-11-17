"""Accumulated board pages. GT is never consumed; output pixels are source pixels."""
import cv2
import numpy as np
from .vision import small, measure_features
from .storage import write, read, key
import os

PAGE_VERSION = '2026-11-17.pages-21'
OPENCV_CHUNK_SIZE = 128


def observation_cache(root, frames, config, ink_signature=None):
    inputs = [frames,config.board,config.analysis_width,config.roi]
    if ink_signature is not None:
        inputs.append(ink_signature)
    return root / 'cache' / 'page-observations' / key(inputs, 'page-measurements-3')


def save_observation_chunk(path, ink, mask, sharp, shape):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as temp:
        temporary_path = temp.name
    try:
        np.savez_compressed(temporary_path, ink=ink, mask=mask, sharp=sharp, shape=shape)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def capture_opencv_observations(root, frames, config):
    """Write observations already computed by the change analysis."""
    folder = observation_cache(root, frames, config)
    folder.mkdir(parents=True, exist_ok=True)
    inks, masks, sharp = [], [], []
    path = None

    def capture(index, ink, mask, sharpness, shape):
        nonlocal path
        if index % OPENCV_CHUNK_SIZE == 0:
            candidate = folder / f'features-{index:06d}.npz'
            path = None if candidate.exists() else candidate
        if path is None:
            return
        inks.append(ink)
        masks.append(mask)
        sharp.append(sharpness)
        if len(inks) == OPENCV_CHUNK_SIZE or index + 1 == len(frames):
            save_observation_chunk(path, inks, masks, sharp, shape)
            inks.clear()
            masks.clear()
            sharp.clear()

    return capture


def observations(root, folder, frames, config, progress=None, *, ink_observation=None, ink_signature=None, person_observation=None, person_signature=None):
    """Checkpoint packed measurements, independently of page decision thresholds."""
    signature=dict(ink=ink_signature,person=person_signature) if person_signature is not None else ink_signature
    folder = observation_cache(root, frames, config, signature)
    folder.mkdir(parents=True, exist_ok=True)
    chunks = []
    chunk_size = 16 if ink_observation is not None or person_observation is not None else OPENCV_CHUNK_SIZE
    base_folder = observation_cache(root, frames, config) if ink_observation is not None or person_observation is not None else None
    base_start, base = None, None
    for start in range(0, len(frames), chunk_size):
        path = folder / f'features-{start:06d}.npz'
        if not path.exists():
            inks, masks, sharp = [], [], []
            if base_folder is not None:
                first = start - start % OPENCV_CHUNK_SIZE
                if base_start != first:
                    base_start, base = first, None
                    base_path = base_folder / f'features-{first:06d}.npz'
                    if base_path.exists():
                        with np.load(base_path) as cached:
                            base = {k: cached[k] for k in ('ink', 'mask', 'sharp', 'shape')}
            for index, f in enumerate(frames[start:start+chunk_size], start + 1):
                image = cv2.imread(str(root / f['image']))
                if image is None:
                    raise ValueError(f"Unreadable source {f['id']}")
                if base is None:
                    measured = measure_features(small(image, config), config.board)
                    shape = measured['ink'].shape
                    mask = np.packbits(measured['foreground'])
                    sharpness = measured['ink_sharpness']
                    ink = measured['ink']
                    base_foreground = measured['foreground']
                else:
                    offset = index - 1 - base_start
                    shape = tuple(base['shape'])
                    mask = base['mask'][offset]
                    sharpness = base['sharp'][offset]
                    ink = np.unpackbits(base['ink'][offset], count=int(np.prod(shape))).reshape(shape).astype(bool)
                    base_foreground = np.unpackbits(mask, count=int(np.prod(shape))).reshape(shape).astype(bool)
                if person_observation is not None:
                    foreground=person_observation(f['id'],image,shape)
                    if np.asarray(foreground).shape!=shape:
                        raise ValueError('Person observation must match analysis geometry')
                    mask=np.packbits(base_foreground | foreground)
                if ink_observation is not None:
                    if progress:
                        progress(f"심층 모드 · LectureNet 판서 관측 {index}/{len(frames)}")
                    ink = ink_observation(image, shape)
                if person_observation is not None:
                    ink=ink & ~foreground
                inks.append(np.packbits(ink))
                masks.append(mask)
                sharp.append(sharpness)
            save_observation_chunk(path, inks, masks, sharp, shape)
        with np.load(path) as data:
            chunks.append({k: data[k].copy() for k in data.files})
        if progress:
            progress(f"완성 판서 관측 {min(start+chunk_size,len(frames))}/{len(frames)}")
    if not chunks:
        return None
    return dict(ink=np.concatenate([c['ink'] for c in chunks]),
                mask=np.concatenate([c['mask'] for c in chunks]),
                sharp=np.concatenate([c['sharp'] for c in chunks]), shape=tuple(chunks[0]['shape']))


def opencv_feature_reader(root, frames, config, *, ink_signature=None):
    """Read a bounded number of cached observation chunks and map to frame geometry."""
    from functools import lru_cache

    folder = observation_cache(root, frames, config, ink_signature)
    indices = {frame['id']: index for index, frame in enumerate(frames)}

    @lru_cache(maxsize=2)
    def load_chunk(start):
        path = folder / f'features-{start:06d}.npz'
        if not path.exists():
            return None
        with np.load(path) as data:
            return {name: data[name].copy() for name in ('ink', 'mask', 'shape')}

    def map_to_frame(mask_2d, frame_shape):
        h, w = frame_shape
        if tuple(config.roi) == (0., 0., 1., 1.) and mask_2d.shape == (h, w):
            return mask_2d
        rx, ry, rw, rh = config.roi
        x0, y0 = int(rx * w), int(ry * h)
        x1, y1 = max(int((rx + rw) * w), x0 + 1), max(int((ry + rh) * h), y0 + 1)
        out = np.zeros((h, w), dtype=bool)
        out[y0:y1, x0:x1] = cv2.resize(mask_2d.astype(np.uint8), (x1 - x0, y1 - y0),
                                       interpolation=cv2.INTER_NEAREST) > 0
        return out

    def read_features(frame_id, image):
        index = indices.get(frame_id)
        if index is None:
            return None
        start = index - index % OPENCV_CHUNK_SIZE
        chunk = load_chunk(start)
        if chunk is None:
            return None
        shape = tuple(int(v) for v in chunk['shape'])
        count = int(np.prod(shape))
        offset = index - start
        unpack = lambda name: np.unpackbits(chunk[name][offset], count=count).reshape(shape).astype(bool)
        frame_shape = image.shape[:2]
        return dict(
            ink=map_to_frame(unpack('ink'), frame_shape),
            foreground=map_to_frame(unpack('mask'), frame_shape),
        )

    return read_features


def persistent_border_structures(ink_frequency,foreground_frequency,bounds):
    """Exclude observed static border furniture, not a frequently standing actor."""
    h,w=ink_frequency.shape;x0,y0,x1,y1=bounds;bw,bh=x1-x0,y1-y0
    output=np.zeros((h,w),bool)
    visible_frequency=np.maximum(1-foreground_frequency,.01)
    stable_ink=(ink_frequency/visible_frequency>=.85)&(ink_frequency>=.2)
    for kind,stable in [('ink',stable_ink),('foreground',foreground_frequency>=.95)]:
        joined=cv2.morphologyEx(stable.astype('uint8'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(joined)
        for i in range(1,count):
            x,y,cw,ch,area=map(int,stats[i])
            horizontal=(cw>bw*.15 and cw/ch>=15 and 4<=ch<bh*.09 and y+ch>y1-bh*.09)
            vertical=(ch>bh*.15 and 3<=cw<bw*.05 and (x<x0+bw*.04 or x+cw>x1-bw*.04))
            border=x<x0+bw*.04 or x+cw>x1-bw*.04 or y<y0+bh*.04 or y+ch>y1-bh*.06
            thin_static=kind=='foreground' and border and (area<bw*bh*.015 or max(cw/ch,ch/cw)>6)
            if horizontal or vertical or thin_static:
                output[max(0,y-2):min(h,y+ch+2),max(0,x-2):min(w,x+cw+2)]=True
    return output


def localized_loss_region(removed,reference):
    """A substantial local stroke loss must not be diluted by the whole board."""
    minimum=max(12,int(removed.size*.00005))
    if int(removed.sum())<minimum:return None
    horizontal=max(3,int(round(removed.shape[1]*.025))|1)
    joined=cv2.dilate(removed.astype('uint8'),np.ones((5,horizontal),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(joined)
    hits=np.bincount(labels[removed],minlength=count)
    for i in np.argsort(hits[1:])[::-1]+1:
        if hits[i]<minimum:break
        yy,xx=np.nonzero(removed & (labels==i));x,y=int(xx.min()),int(yy.min());w,h=int(xx.max()-x+1),int(yy.max()-y+1)
        x0,y0=max(0,x-3),max(0,y-3);x1,y1=min(reference.shape[1],x+w+3),min(reference.shape[0],y+h+3)
        before=(reference|removed)[y0:y1,x0:x1]
        fraction=float(hits[i]/max(1,before.sum()))
        if fraction>=.5:
            return dict(mask=removed&(labels==i),pixels=int(hits[i]),fraction=fraction,box=[x0,y0,x1,y1])
    return None


def overlapping_writing(before, after, before_mask, after_mask, transform):
    """Require retained, spatially distributed writing across a camera transform."""
    h,w=before.shape
    def warp(image,border=0):
        return cv2.warpAffine(image.astype('uint8'),transform,(w,h),
                              flags=cv2.INTER_NEAREST,borderValue=border).astype(bool)
    before=before&~before_mask
    after=after&~after_mask
    valid=~warp(np.zeros_like(before),1)
    shifted=warp(before)
    # Matching the overlap alone is insufficient when a scroll moves real
    # content offscreen: an original from either side may then be incomplete.
    inverse = cv2.invertAffineTransform(transform)
    retained = cv2.warpAffine(np.ones_like(after, dtype='uint8'), inverse, (w,h),
                             flags=cv2.INTER_NEAREST).astype(bool)
    if (before&retained).sum()<before.sum()*.85 or (after&valid).sum()<after.sum()*.85:
        return False
    common=~(warp(before_mask,1)|after_mask)
    old=shifted&common
    new=after&common
    if min(old.sum(),new.sum())<100:
        return False
    ys,xs=np.where(old)
    if np.ptp(xs)<w*.2 or np.ptp(ys)<h*.15:
        return False
    kernel=np.ones((3,3),np.uint8)
    def coverage(a,b):
        return (a & cv2.dilate(b.astype('uint8'),kernel).astype(bool)).sum()/a.sum()
    return bool(min(coverage(old,new),coverage(new,old))>=.85)


def group_pages(frames, data, config, duration, metrics=(), diagnostic=None, source_detail=None):
    """Accumulate additions; split only on sustained, visible loss of old writing.

    Missing pixels underneath foreground never vote for erasure. Deletion sweeps
    have a settling period so each partly wiped frame cannot create a page.
    """
    if not frames:
        return dict(pages=[], events=[])
    data=dict(data,ink=data['ink'].copy(),mask=data['mask'].copy())
    alignment_events=[]; aligned_ids=set();alignment_steps=[];epoch_start=0
    shape = tuple(map(int,data['shape'])); n = int(np.prod(shape)); kernel = np.ones((3,3),np.uint8)
    def unpack(kind,i):
        return np.unpackbits(data[kind][i],count=n).reshape(shape).astype(bool)
    def near(a):
        return cv2.dilate(a.astype('uint8'),kernel).astype(bool)
    metric_by_id={m['id']:m for m in metrics}
    for i,f in enumerate(frames):
        metric=metric_by_id.get(f['id'],{}); camera=metric.get('camera',{})
        matrix=camera.get('transform')
        if metric.get('event')=='camera_motion' and camera.get('verified') and matrix:
            mat=np.asarray(matrix,dtype='float32')
            small_shift=abs(mat[0,2])<shape[1]*.05 and abs(mat[1,2])<shape[0]*.05
            small_motion=(small_shift and abs(camera.get('scale',1)-1)<.03
                          and abs(camera.get('rotation_degrees',0))<2)
            supported_view=(not small_motion and i>0
                and overlapping_writing(unpack('ink',i-1),unpack('ink',i),
                                        unpack('mask',i-1),unpack('mask',i),mat))
            if small_motion or supported_view:
                alignment_steps.append((epoch_start,i,mat))
                aligned_ids.add(f['id'])
                alignment_events.append(dict(time=f['time'],kind='analysis_camera_alignment',transform=matrix,
                                             verified_writing_overlap=supported_view,
                                             output_pixels_unchanged=True))
        if metric.get('event') in ('camera_motion','scene_cut') and f['id'] not in aligned_ids:
            epoch_start=i
    frame_transforms=[None]*len(frames)
    if alignment_steps:
        steps_by_epoch={}
        for epoch,step_index,step in alignment_steps:
            steps_by_epoch.setdefault(epoch,[]).append((step_index,step))
        for epoch,steps in steps_by_epoch.items():
            end_by_index={step_index:np.vstack([step,[0,0,1]]).astype('float32') for step_index,step in steps}
            running=np.eye(3,dtype='float32')
            changed=False
            for j in range(steps[-1][0]-1,epoch-1,-1):
                step_mat=end_by_index.get(j+1)
                if step_mat is not None:
                    running=running @ step_mat
                    changed=True
                if changed:
                    frame_transforms[j]=running.copy()
        for j,transform in enumerate(frame_transforms):
            if transform is not None:
                mat=transform[:2]
                for kind in ('ink','mask'):
                    warped=cv2.warpAffine(unpack(kind,j).astype('uint8'),mat,(shape[1],shape[0]),
                        flags=cv2.INTER_NEAREST,borderValue=1 if kind=='mask' else 0)
                    data[kind][j]=np.packbits(warped)
    # Static frame/rail components at the image edge are not inscriptions.
    # Derive exclusions from source observations, never from annotation masks.
    sample=np.linspace(0,len(frames)-1,min(64,len(frames)),dtype=int)
    frequency=sum(unpack('ink',int(j)).astype('float32') for j in sample)/len(sample)
    fixtures=np.zeros(shape,bool);h,w=shape
    # A pair of long, persistent opposite rails provides a source-only board
    # rectangle. Without that evidence, retain the configured ROI in full.
    edge_support=frequency>.2
    rows=edge_support.sum(1);cols=edge_support.sum(0)
    top=np.flatnonzero((np.arange(h)<h*.2)&(rows>w*.45))
    bottom=np.flatnonzero((np.arange(h)>h*.8)&(rows>w*.45))
    left=np.flatnonzero((np.arange(w)<w*.2)&(cols>h*.45))
    right=np.flatnonzero((np.arange(w)>w*.8)&(cols>h*.45))
    bounds=[0,0,w,h]
    if len(top) and len(bottom):
        bounds[1]=int(top.max()+3);bounds[3]=int(bottom.min()-2)
    if len(left) and len(right):
        bounds[0]=int(left.max()+3);bounds[2]=int(right.min()-2)
    xx,yy=np.meshgrid(np.arange(w),np.arange(h))
    fixtures |= (xx<bounds[0])|(xx>=bounds[2])|(yy<bounds[1])|(yy>=bounds[3])
    foreground_frequency=sum(unpack('mask',int(j)).astype('float32') for j in sample)/len(sample)
    fixtures |= persistent_border_structures(frequency,foreground_frequency,bounds)
    x0,y0,x1,y1=bounds;bw,bh=x1-x0,y1-y0
    border_band=(xx<x0+bw*.035)|(xx>x1-bw*.035)|(yy<y0+bh*.04)|(yy>y1-bh*.08)
    # Static furniture can alternate between the foreground and ink labels.
    # Keep this exclusion at the board perimeter, never over the whole lecturer.
    fixtures |= cv2.dilate((border_band & (foreground_frequency>.5)).astype('uint8'),np.ones((9,9),np.uint8)).astype(bool)
    persistent_unknown=(foreground_frequency>=.95)&~fixtures
    unknown_area=float(persistent_unknown.mean())
    fixtures=near(fixtures)
    fixtures_for=lambda i:fixtures
    raw_unpack=unpack
    def unpack(kind,i):
        value=raw_unpack(kind,i)
        mask=cv2.dilate(raw_unpack('mask',i).astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
        return (value & ~mask & ~fixtures) if kind=='ink' else (mask & ~fixtures)
    times = np.array([f['time'] for f in frames])
    def aligned_detail(index):
        detail=source_detail(index)
        transform=frame_transforms[index]
        if transform is not None:
            detail=cv2.warpAffine(detail,transform[:2],(shape[1],shape[0]))
        return detail

    def retained_source_strokes(candidate, onset, end):
        if source_detail is None:
            return False
        previous=[j for j in range(max(start,onset-4),onset)]
        if not previous:
            return False
        region=candidate['mask']
        # Compare local contrast at the reported loss pixels, not overall
        # patch similarity (unaffected neighbouring letters would dominate).
        anchor=np.median([aligned_detail(j)[region] for j in previous],axis=0)
        strong=np.abs(anchor)>=5
        if strong.sum()<max(5,region.sum()*.35):
            return False
        votes=[]
        for j in sorted({max(onset,end-2),end}):
            visible=~unpack('mask',j)[region]
            check=strong&visible
            if check.sum()<strong.sum()*.75:
                continue
            current=aligned_detail(j)[region][check]
            base=anchor[check]
            votes.append(float((current*base>=base**2*.55).mean()))
        return len(votes)==2 and min(votes)>=.70
    # Counts express elapsed observation time, including with non-default sampling.
    confirm = max(2, int(np.ceil(3.0/config.sample_seconds)))
    absence = max(3, int(np.ceil(2.0/config.sample_seconds)))
    stable = np.zeros(shape,np.uint16); missing=stable.copy()
    reference=np.zeros(shape,bool)
    blank_streak=np.zeros(shape,np.uint16);last_blank=np.full(shape,-1,np.int32);last_positive=np.full(shape,-1,np.int32);evidence_history={}
    frame_indices={f['id']:i for i,f in enumerate(frames)}
    history={};activity_history={};last_activity=np.full(shape,-1,np.int32);last_visible_ink=np.zeros(shape,bool);logged_corrections=set()
    last_page_target=None
    pages=[]; events=list(alignment_events); start=0; erasing=False; last_loss=-1e9; scene=0; pending_loss=0; pending_target=None; pending_onset=0; pending_started=-1e9; pending_removed=np.zeros(shape,bool);pending_onsets=np.full(shape,-1,np.int32);pending_visible_steps=np.zeros(shape,np.uint16)
    by_metric={m['id']:m for m in metrics}
    def emit(stop,target,reason):
        nonlocal start,last_page_target
        if stop <= start:return
        original_target=target
        blank_at_stop,positive_at_stop=evidence_history.get(stop,(last_blank,last_positive))
        recent_votes=sum(unpack('ink',j).astype('uint8') for j in range(max(start,stop-4),stop))
        provisional=(recent_votes>=2)&(positive_at_stop>blank_at_stop)&~fixtures
        new_provisional=int((provisional & ~near(target)).sum())
        target=target|provisional
        if int(target.sum())<100:return
        candidates=[]
        for j in range(start,stop):
            ink,mask=unpack('ink',j),unpack('mask',j)
            readable=float((target & near(ink) & ~mask).sum()/max(1,target.sum()))
            hidden=float((target & mask).sum()/max(1,target.sum()))
            extra=float((ink & ~near(target)).sum()/max(1,target.sum()))
            score=readable-.6*extra-.15*hidden
            candidates.append(dict(source_frame_id=frames[j]['id'],time=float(times[j]),score=score,
                                   readable_fraction=readable,hidden_fraction=hidden,extra_fraction=extra,
                                   foreground_fraction=float(mask.mean()),ink_sharpness=float(data['sharp'][j])))
        candidates.sort(key=lambda c:(c['score'],c['readable_fraction'],-c['hidden_fraction'],-c['foreground_fraction'],c['ink_sharpness'],c['time']),reverse=True)
        # Threshold/raster noise of at most five analysis pixels is not a
        # reason to prefer a lecturer entering an otherwise complete board.
        # Keep both content and score constraints so a newly added symbol
        # cannot be traded for a globally smaller foreground mask.
        leader=candidates[0];tolerance=5/max(1,int(target.sum()))
        equivalent=[c for c in candidates if c['score']>=leader['score']-tolerance-1e-12
                    and c['readable_fraction']>=leader['readable_fraction']-tolerance-1e-12
                    and c['hidden_fraction']<=leader['hidden_fraction']+tolerance+1e-12]
        equivalent.sort(key=lambda c:(-c['foreground_fraction'],c['score'],c['ink_sharpness'],c['time']),reverse=True)
        chosen_ids={c['source_frame_id'] for c in equivalent}
        candidates=equivalent+[c for c in candidates if c['source_frame_id'] not in chosen_ids]
        best=candidates[0]
        if reason=='confirmed_erasure_or_revision' and last_page_target is not None:
            novel_mask=target & ~near(last_page_target)
            count,labels,stats,_=cv2.connectedComponentsWithStats(novel_mask.astype('uint8'))
            # Isolated threshold flecks around erased strokes and the frame
            # cannot turn a partly wiped board into another completed page.
            discernible=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=5]
            novel=int(np.isin(labels,discernible).sum())
            if novel<max(5,int(target.size*.00002)):
                events.append(dict(time=float(times[stop]),kind='erasure_continuation_not_a_completed_page',
                    novel_pixels=novel,raw_novel_pixels=int(novel_mask.sum()),best_readable_fraction=best['readable_fraction']))
                # A suppressed wipe belongs to the preceding board, not the
                # next topic. Otherwise its timestamps and donors would be
                # silently assigned to a future, incompatible board.
                previous=pages[-1]
                previous['end']=float(times[stop])
                previous['source_frame_ids'].extend(f['id'] for f in frames[start:stop])
                previous.setdefault('suppressed_erasure_intervals',[]).append(dict(start=float(times[start]),end=float(times[stop]),reason='no_discernible_new_writing'))
                start=stop
                if diagnostic:
                    path=diagnostic/(previous['id']+'.candidates.json')
                    saved=read(path);saved['page']=previous;write(path,saved)
                return False
        flags=[]
        if new_provisional>=8:flags.append('provisional_terminal_writing')
        if original_target.sum()<100:flags.append('insufficient_stable_observations')
        if best['readable_fraction']<.97:
            flags.append('complete_original_not_observed')
        if unknown_area>.03:
            flags.append('persistent_foreground_unobserved')
        if best['foreground_fraction']>.03:
            flags.append('foreground_present_original_used')
        if best['extra_fraction']>.05:
            flags.append('terminal_content_uncertain')
        selected_index=frame_indices[best['source_frame_id']]
        transform=frame_transforms[selected_index] if frame_transforms[selected_index] is not None else np.eye(3,dtype='float32')
        inverse=cv2.invertAffineTransform(transform[:2].astype('float32'))
        native_target=cv2.warpAffine(target.astype('uint8'),inverse,(shape[1],shape[0]),flags=cv2.INTER_NEAREST).astype(bool)
        native_board=cv2.warpAffine((~fixtures_for(selected_index)).astype('uint8'),inverse,(shape[1],shape[0]),flags=cv2.INTER_NEAREST).astype(bool)
        page=dict(id=f'p{len(pages):05d}',scene=scene,start=float(times[start]),
                  end=float(times[stop]) if stop<len(frames) else duration,
                  source_frame_ids=[f['id'] for f in frames[start:stop]],
                  selected_frame_id=best['source_frame_id'],selection_reason='terminal_readable_writing',
                  selection_tolerance_ink_pixels=5,content_equivalent_candidate_ids=[c['source_frame_id'] for c in equivalent],
                  selection_candidates=candidates[:8],boundary_reason=reason,
                  quality_flags=flags,transcript_ids=[],target_ink_pixels=int(target.sum()),
                  original_complete_estimate=not flags,provisional_ink_pixels=new_provisional,terminal_target_coordinate_system='selected_frame_analysis_roi',analysis_to_selected_transform=inverse.tolist())
        pages.append(page)
        last_page_target=target.copy()
        if diagnostic:
            write(diagnostic/(page['id']+'.candidates.json'),dict(page=page,candidates=sorted(candidates,key=lambda c:c['time'])))
            cv2.imwrite(str(diagnostic/(page['id']+'.target.png')),native_target.astype('uint8')*255)
            cv2.imwrite(str(diagnostic/(page['id']+'.board.png')),native_board.astype('uint8')*255)
            blank,positive=evidence_history.get(stop,(last_blank,last_positive))
            def stamp_seconds(indices):
                values=np.full(shape,-1,dtype='float32');known=indices>=0
                values[known]=times[indices[known]]
                return cv2.warpAffine(values,inverse,(shape[1],shape[0]),flags=cv2.INTER_NEAREST,borderValue=-1)
            np.savez_compressed(diagnostic/(page['id']+'.evidence.npz'),last_blank_seconds=stamp_seconds(blank),last_positive_seconds=stamp_seconds(positive))
        return True
    for i,f in enumerate(frames):
        ink,mask=unpack('ink',i),unpack('mask',i)
        metric=by_metric.get(f['id'],{})
        # A verified geometric discontinuity invalidates pixel correspondence.
        discontinuity=metric.get('event') in ('scene_cut','camera_motion') and f['id'] not in aligned_ids
        if discontinuity and i>start:
            emit(i,reference.copy(),'camera_or_scene_change')
            events.append(dict(time=float(times[i]),kind='camera_or_scene_change'))
            reference[:]=False;stable[:]=0;missing[:]=0;start=i;scene+=1;erasing=False;pending_loss=0;pending_target=None;pending_removed[:]=False;history.clear();activity_history.clear();last_activity[:]=-1;last_visible_ink[:]=False;blank_streak[:]=0;last_blank[:]=-1;last_positive[:]=-1;evidence_history.clear();last_page_target=None
        visible=~mask
        stable=np.where(ink, np.minimum(stable+1,60000),np.where(mask,stable,0)).astype('uint16')
        confirmed=stable>=confirm
        evidence_history[i]=(last_blank.copy(),last_positive.copy())
        evidence_history.pop(i-absence-int(4/config.sample_seconds)-confirm-2,None)
        near_ink=near(ink)
        blank_streak=np.where(visible & ~near_ink,np.minimum(blank_streak+1,60000),0).astype('uint16')
        last_blank[blank_streak>=absence]=i
        last_positive[ink]=i
        activity_history[i]=last_activity.copy()
        new_evidence=ink & ~near(last_visible_ink) & ~near(reference)
        if new_evidence.sum()>=3:
            count,labels,stats,_=cv2.connectedComponentsWithStats(new_evidence.astype('uint8'))
            keep=[k for k in range(1,count) if stats[k,cv2.CC_STAT_AREA]>=3]
            last_activity[np.isin(labels,keep)]=i
        last_visible_ink[visible]=ink[visible]
        old=reference.copy()
        activity_history.pop(i-absence-int(4/config.sample_seconds)-confirm-2,None)
        history[i]=old
        history.pop(i-absence-int(4/config.sample_seconds)-confirm-2,None)
        missing=np.where(visible & reference & ~near(ink),np.minimum(missing+1,60000),0).astype('uint16')
        removed=missing>=absence
        loss=int(removed.sum())
        threshold=max(60,int(old.sum()*.08))
        if times[i]-pending_started>4:
            pending_loss=0;pending_target=None;pending_removed[:]=False;pending_onsets[:]=-1
        if loss:
            if pending_target is None:
                pending_started=float(times[i]);pending_onset=max(start+1,i-absence+1)
                pending_target=history.get(pending_onset,old).copy()
            pending_visible_steps[removed & ~pending_removed]=absence-1
            pending_onsets[removed & ~pending_removed]=i-absence+1
            pending_removed |= removed
            pending_loss=int(pending_removed.sum())
        if erasing and pending_loss>=threshold*.25:
            last_loss=float(times[i])
        returned=pending_removed & visible & near(ink)
        pending_removed[returned]=False
        pending_visible_steps=np.where(pending_removed & visible,np.minimum(pending_visible_steps+1,60000),0).astype('uint16')
        pending_loss=int(pending_removed.sum())
        eligible_local=pending_removed & (pending_visible_steps>=max(absence,int(np.ceil(3/config.sample_seconds))))
        local=None
        for _ in range(8):
            candidate=localized_loss_region(eligible_local,old)
            if candidate is None:break
            first=max(start+1,int(pending_onsets[candidate['mask']].min()))
            x0,y0,x1,y1=candidate['box'];padding=max(8,y1-y0);horizontal_padding=max(16,2*(y1-y0))
            timestamps=activity_history.get(first,last_activity)[max(0,y0-padding):min(shape[0],y1+padding),max(0,x0-horizontal_padding):min(shape[1],x1+horizontal_padding)]
            recent=int(timestamps.max(initial=-1))
            quiet=float(times[first]-times[recent]) if recent>=0 else float('inf')
            if quiet>=6:
                if not retained_source_strokes(candidate,first,i):
                    local=candidate;local['quiet_seconds']=quiet if np.isfinite(quiet) else None;break
                events.append(dict(time=float(times[i]),onset=float(times[first]),
                                   kind='source_strokes_still_visible',box=candidate['box'],pixels=candidate['pixels']))
                eligible_local &= ~candidate['mask']
                continue
            marker=(first//confirm,x0//8,y0//8,x1//8,y1//8)
            if marker not in logged_corrections:
                events.append(dict(time=float(times[i]),onset=float(times[first]),kind='in_progress_correction',box=candidate['box'],pixels=candidate['pixels'],quiet_seconds=quiet))
                logged_corrections.add(marker)
            eligible_local &= ~candidate['mask']
        global_major=pending_loss>=max(threshold,int(n*.002))
        if global_major or local is not None:
            onset=pending_onset
            target_before=pending_target
            if local is not None:
                onset=max(start+1,int(pending_onsets[local['mask']].min()))
                target_before=history.get(onset,pending_target)
            # Confirmation trails the first lost stroke. A second part of the
            # same wipe can start before settling even if confirmed afterwards.
            continuation=times[onset]-last_loss<4
            if not erasing and not continuation:
                emitted=emit(onset,target_before,'confirmed_erasure_or_revision')
                if emitted:
                    start=onset
                erasing=True
            elif continuation:
                events.append(dict(time=float(times[i]),onset=float(times[onset]),kind='erasure_sweep_continuation'))
            events.append(dict(time=float(times[i]),onset=float(times[onset]),kind='visible_writing_loss',
                               removed_pixels=pending_loss,reference_pixels=int(old.sum()),local_loss={k:v for k,v in local.items() if k!='mask'} if local else None))
            last_loss=float(times[i]);pending_loss=0;pending_target=None;pending_removed[:]=False;pending_onsets[:]=-1
        reference |= confirmed
        reference[removed]=False
        missing[removed]=0
        if erasing and times[i]-last_loss>=4:
            erasing=False
        # Do not erase a small correction silently: log losses below page threshold.
        if loss and loss<threshold and loss>=20:
            events.append(dict(time=float(times[i]),kind='minor_loss',removed_pixels=loss,threshold=threshold))
    emit(len(frames),reference,'end_of_video')
    if not pages:
        # A short or heavily occluded clip must still retain an observed source.
        counts=[int(unpack('ink',j).sum()) for j in range(len(frames))]
        if max(counts,default=0)>=100:
            j=max(range(len(frames)),key=lambda j:(counts[j],times[j]))
            emit(len(frames),unpack('ink',j),'insufficient_stable_observations')
            pages[-1]['quality_flags'].append('insufficient_stable_observations')
            pages[-1]['original_complete_estimate']=False
    for page in pages:
        page['writing_loss_barriers']=sorted({e['onset'] for e in events if e['kind'] in ('visible_writing_loss','in_progress_correction') and page['start']<=e['onset']<page['end']})
    return dict(pages=pages,events=events,policy=dict(version=PAGE_VERSION,
        addition_confirmation_seconds=3,visible_absence_seconds=2,erasure_fraction=.08,
        minimum_erasure_pixels=60,localized_erasure_minimum=max(12,int(n*.00005)),localized_absence_seconds=3,localized_min_quiet_seconds=6,localized_erasure_fraction=.5,erasure_settle_seconds=4,uses_ground_truth=False,
        output_pixels='selected_original_only',source_inferred_board_bounds=bounds,persistent_unknown_fraction=unknown_area))


def strip_board_furniture(mask):
    """Remove long straight horizontal/vertical board rails from an ink mask."""
    binary = np.asarray(mask, dtype=bool)
    total = int(binary.sum())
    if total == 0:
        return binary
    u8 = binary.astype(np.uint8) * 255
    height, width = u8.shape
    horiz = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((1, max(3, width // 4)), np.uint8))
    vert = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((max(3, height // 4), 1), np.uint8))
    rails = cv2.dilate(horiz | vert, np.ones((5, 5), np.uint8)) > 0
    cleaned = binary & ~rails
    # Preserve synthetic line-only test masks where directional filtering removes nearly everything.
    return cleaned if int(cleaned.sum()) >= max(1, int(total * 0.15)) else binary


def suppress_bottom_audience(person_mask, writing_mask):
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


def audience_rail_cutoff(terminal_ink, audience_mask):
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


def _extract_crisp_board_writing(img, board, ink_mask, person_raw):
    """Extract clean non-person handwriting strokes and stroke pixel count."""
    clean_ink = strip_board_furniture(ink_mask)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (25, 25), 0)
    hp = np.abs(gray.astype(np.int16) - blur.astype(np.int16)) > 18
    hp = strip_board_furniture(hp & board)

    b_eff = board.copy()
    hp_eff = hp.copy()
    clean_eff = clean_ink.copy()
    person_dil = np.zeros(board.shape, dtype=bool)
    occ_frac = 0.0
    if person_raw is not None and np.any(person_raw):
        de = suppress_bottom_audience(person_raw, clean_ink)
        cut_y = audience_rail_cutoff(ink_mask, person_raw & ~de)
        if cut_y is not None and clean_ink[:cut_y, :].any():
            b_eff[cut_y:, :] = False
            hp_eff[cut_y:, :] = False
            clean_eff[cut_y:, :] = False
            de = suppress_bottom_audience(person_raw, clean_eff)
        person_dil = cv2.dilate(de.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        occ_frac = int((person_dil & b_eff).sum()) / max(1, int(b_eff.sum()))

    visible_board = b_eff & ~person_dil
    if not visible_board.any():
        visible_board = b_eff
    crisp_visible = hp_eff & visible_board
    # Fall back to temporal terminal ink on synthetic flat-block inputs where high-pass is sparse.
    match_ink = crisp_visible if int(crisp_visible.sum()) >= max(400, int(0.20 * int(clean_eff.sum()))) else (clean_eff & visible_board)
    num, _, stats, _ = cv2.connectedComponentsWithStats(crisp_visible.astype(np.uint8))
    stroke_px = sum(
        int(stats[k, cv2.CC_STAT_AREA])
        for k in range(1, num)
        if 6 <= int(stats[k, cv2.CC_STAT_AREA]) <= 1500
    )
    return visible_board, match_ink, stroke_px, occ_frac, int(b_eff.sum())


def _sift_board_match(sift, matcher, item_a, item_b):
    """Estimate affine alignment and clean-writing retention between two pages."""
    _, img_a, board_a, ink_a = item_a[:4]
    _, img_b, board_b, ink_b = item_b[:4]
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    mask_a = (board_a.astype(np.uint8) * 255) if board_a.any() else None
    mask_b = (board_b.astype(np.uint8) * 255) if board_b.any() else None
    kp_a, des_a = sift.detectAndCompute(gray_a, mask_a)
    kp_b, des_b = sift.detectAndCompute(gray_b, mask_b)
    if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
        kp_a, des_a = sift.detectAndCompute(gray_a, None)
        kp_b, des_b = sift.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
        return None
    pairs = matcher.knnMatch(des_a, des_b, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good])
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good])
    transform, inliers = cv2.estimateAffinePartial2D(
        pts_a, pts_b, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000
    )
    if transform is None or inliers is None or int(inliers.sum()) < 8:
        return None
    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
    rot = abs(float(np.degrees(np.arctan2(transform[1, 0], transform[0, 0]))))
    if not (0.28 <= scale <= 3.6) or rot > 8.0:
        return None
    height, width = gray_b.shape
    warped_ink_a = cv2.warpAffine(ink_a.astype(np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST) > 0
    warped_board_a = cv2.warpAffine(board_a.astype(np.uint8), transform, (width, height), flags=cv2.INTER_NEAREST) > 0
    common = warped_board_a & board_b
    if int(common.sum()) < 0.15 * min(int(board_a.sum()), int(board_b.sum())):
        return None
    ink_a_common = int((warped_ink_a & common).sum())
    ink_b_common = int((ink_b & common).sum())
    if min(ink_a_common, ink_b_common) < 150:
        return None
    cov_a = ink_a_common / max(1, int(warped_ink_a.sum()))
    cov_b = ink_b_common / max(1, int(ink_b.sum()))
    if max(cov_a, cov_b) < 0.45:
        return None
    radius = max(7, min(17, int(round(7 * max(scale, 1.0 / scale))))) | 1
    kernel = np.ones((radius, radius), np.uint8)
    ink_b_dil = cv2.dilate(ink_b.astype(np.uint8), kernel) > 0
    ink_a_dil = cv2.dilate(warped_ink_a.astype(np.uint8), kernel) > 0
    ret_ab = int((warped_ink_a & ink_b_dil & common).sum()) / max(1, ink_a_common)
    ret_ba = int((ink_b & ink_a_dil & common).sum()) / max(1, ink_b_common)
    return dict(
        inliers=int(inliers.sum()),
        scale=scale,
        ret_ab=ret_ab,
        ret_ba=ret_ba,
        cov_a=cov_a,
        cov_b=cov_b,
        ink_a=ink_a_common,
        ink_b=ink_b_common,
    )


def consolidate_camera_pages(root, folder, pages, frames, config, person_detector=None):
    """Deduplicate pan/zoom fragments and short transition sweeps after camera motion."""
    if len(pages) <= 1 or not any(p.get('boundary_reason') == 'camera_or_scene_change' for p in pages):
        return pages
    by_id = {frame['id']: frame for frame in frames}
    items = []
    for page in pages:
        board_path = root / page['analysis_board_mask']
        ink_path = root / page['terminal_ink_mask']
        src_path = root / by_id[page['selected_frame_id']]['image']
        board_raw = cv2.imread(str(board_path), cv2.IMREAD_GRAYSCALE)
        ink_raw = cv2.imread(str(ink_path), cv2.IMREAD_GRAYSCALE)
        img_raw = cv2.imread(str(src_path))
        if board_raw is None or ink_raw is None or img_raw is None:
            return pages
        img = small(img_raw, config)
        target_shape = (img.shape[1], img.shape[0])
        board = (cv2.resize(board_raw, target_shape, interpolation=cv2.INTER_NEAREST) > 0
                 if board_raw.shape != img.shape[:2] else board_raw > 0)
        ink_mask = (cv2.resize(ink_raw, target_shape, interpolation=cv2.INTER_NEAREST) > 0
                    if ink_raw.shape != img.shape[:2] else ink_raw > 0)
        person_raw = None
        if person_detector is not None:
            pm = np.asarray(person_detector(img_raw), dtype=bool)
            if pm.shape != img.shape[:2]:
                pm = cv2.resize(pm.astype(np.uint8), target_shape, interpolation=cv2.INTER_NEAREST) > 0
            person_raw = pm
        vis_board, match_ink, stroke_px, occ_frac, board_area = _extract_crisp_board_writing(
            img, board, ink_mask, person_raw
        )
        items.append((page, img, vis_board, match_ink, stroke_px, occ_frac, board_area))

    def _is_empty_or_wipe(entry):
        pg, _, _, _, strokes, occ_f, b_area = entry
        dur = pg['end'] - pg['start']
        if pg.get('boundary_reason') == 'camera_or_scene_change' and dur <= 2.6:
            return True
        if person_detector is not None:
            if strokes < max(1500, int(0.016 * b_area)):
                return True
            if dur <= 3.5 and occ_f >= 0.12:
                return True
            if dur <= 4.5 and strokes < max(2600, int(0.022 * b_area)):
                return True
        elif dur <= 4.0 and int(entry[3].sum()) < max(3500, int(0.025 * b_area)):
            return True
        return False

    substantial = [item for item in items if not _is_empty_or_wipe(item)]
    kept = substantial if substantial else items

    def _rep_score(entry):
        # Prefer lower person occlusion first when picking representative, then crisp stroke count.
        pg, _, _, m_ink, strokes, occ_f, _ = entry
        clear_tier = 1 if occ_f <= 0.04 else 0
        return (clear_tier, round(-occ_f, 2), strokes, int(m_ink.sum()), pg['end'] - pg['start'])

    sift = cv2.SIFT_create(nfeatures=1500)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    clusters = []
    for item in kept:
        placed = False
        for ci in range(len(clusters) - 1, max(-1, len(clusters) - 8), -1):
            cluster = clusters[ci]
            anchor_item = cluster['anchor']
            rep_item = cluster['rep']
            match_rep = _sift_board_match(sift, matcher, rep_item, item)
            if match_rep is None:
                continue
            min_ret = min(match_rep['ret_ab'], match_rep['ret_ba'])
            same_state = (
                min_ret >= 0.68
                or (match_rep['ret_ab'] >= 0.78 and match_rep['cov_a'] >= 0.55
                    and match_rep['ink_b'] >= match_rep['ink_a'] * 0.85)
                or (match_rep['ret_ba'] >= 0.78 and match_rep['cov_b'] >= 0.55
                    and match_rep['ink_a'] >= match_rep['ink_b'] * 0.85)
            )
            if not same_state:
                continue
            if rep_item is not anchor_item:
                match_anchor = _sift_board_match(sift, matcher, anchor_item, item)
                if match_anchor is not None and match_anchor['ret_ab'] < 0.60:
                    continue
                if match_anchor is None and min(match_rep['cov_a'], match_rep['cov_b']) < 0.50:
                    continue
            cluster['members'].append(item)
            new_rep = max(cluster['members'], key=_rep_score)
            anchor_to_rep = _sift_board_match(sift, matcher, anchor_item, new_rep) if new_rep is not anchor_item else None
            if new_rep is anchor_item or (anchor_to_rep is not None and anchor_to_rep['cov_a'] >= 0.65 and anchor_to_rep['ret_ab'] >= 0.60):
                cluster['rep'] = new_rep
            placed = True
            break
        if not placed:
            clusters.append(dict(anchor=item, rep=item, members=[item]))

    # Pass 2: absorb nearby duplicates across camera pans, immediate drafts, and zoomed-in repeats.
    merged_away = set()
    for i in range(len(clusters)):
        if i in merged_away:
            continue
        rep_i = clusters[i]['rep']
        for j in range(i + 1, min(len(clusters), i + 7)):
            if j in merged_away:
                continue
            rep_j = clusters[j]['rep']
            m = _sift_board_match(sift, matcher, rep_i, rep_j)
            if m is None:
                continue
            near = (j - i) <= 2
            equivalent = min(m['ret_ab'], m['ret_ba']) >= 0.70 and min(m['cov_a'], m['cov_b']) >= 0.65
            supersedes = near and (m['ret_ab'] >= 0.78 and m['cov_a'] >= 0.80 and m['ink_b'] >= m['ink_a'] * 1.05)
            contained_repeat = near and (m['ret_ba'] >= 0.82 and m['cov_b'] >= 0.80 and m['ink_a'] >= m['ink_b']
                                         and ((rep_j[0]['end'] - rep_j[0]['start']) <= 6.0 or rep_j[5] >= 0.15))
            if contained_repeat:
                clusters[i]['members'].extend(clusters[j]['members'])
                merged_away.add(j)
            elif supersedes or equivalent:
                clusters[j]['members'].extend(clusters[i]['members'])
                if equivalent and _rep_score(rep_i) > _rep_score(rep_j):
                    clusters[j]['rep'] = rep_i
                merged_away.add(i)
                break
    clusters = [c for idx, c in enumerate(clusters) if idx not in merged_away]

    frame_order = {frame['id']: idx for idx, frame in enumerate(frames)}
    consolidated = []
    for idx, cluster in enumerate(clusters):
        members = cluster['members']
        rep_page = cluster['rep'][0]
        merged = dict(rep_page)
        merged['id'] = f'p{idx:05d}'
        merged['start'] = float(min(m[0]['start'] for m in members))
        merged['end'] = float(max(m[0]['end'] for m in members))
        all_fids = sorted(
            {fid for m in members for fid in m[0]['source_frame_ids']},
            key=lambda fid: frame_order.get(fid, 0),
        )
        merged['source_frame_ids'] = all_fids
        ranked_equiv = list(dict.fromkeys(
            list(rep_page.get('content_equivalent_candidate_ids', []))
            + [rep_page['selected_frame_id']]
            + [fid for m in sorted(members, key=_rep_score, reverse=True)
               for fid in (list(m[0].get('content_equivalent_candidate_ids', []))[:3] + [m[0]['selected_frame_id']])]
        ))
        merged['content_equivalent_candidate_ids'] = [fid for fid in ranked_equiv if fid in all_fids]
        merged['consolidated_source_pages'] = [m[0]['id'] for m in members]
        merged['boundary_reason'] = members[-1][0]['boundary_reason']
        consolidated.append(merged)
    return consolidated


def build_pages(root,folder,frames,config,duration,metrics,progress=None, *, person_detector=None, **observation_options):
    from functools import lru_cache

    @lru_cache(maxsize=24)
    def source_detail(i):
        gray=cv2.cvtColor(small(cv2.imread(str(root / frames[i]['image'])),config),cv2.COLOR_BGR2GRAY).astype('float32')
        return gray-cv2.GaussianBlur(gray,(0,0),2)

    data=observations(root,folder,frames,config,progress, **observation_options)
    result=group_pages(frames,data,config,duration,metrics,folder,source_detail) if data else dict(pages=[],events=[])
    for page in result['pages']:
        for field,suffix in [('terminal_ink_mask','.target.png'),('analysis_board_mask','.board.png'),('terminal_absence_evidence','.evidence.npz')]:
            page[field]=(folder/(page['id']+suffix)).relative_to(root).as_posix()
    result['pages'] = consolidate_camera_pages(root, folder, result['pages'], frames, config, person_detector=person_detector)
    return result
