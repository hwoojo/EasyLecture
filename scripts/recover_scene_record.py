"""Re-search a frozen writing-state interval and synthesize observed board regions."""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from easylecture.scene_recovery import recover_scene,register_candidate
from easylecture.vision import measure_features,crop
from easylecture.storage import digest
from segmentation_yolo import Yolo


def recover(record, frozen, output, selected_ids, search_range=None):
    m=json.loads((record/'manifest.json').read_text())
    byid={f['id']:f for f in m['source_frames']}
    proposals=json.loads(frozen.read_text())['proposals']
    if len(proposals)!=len(selected_ids):raise ValueError('Provide one selected ID per interval')
    model=Yolo();cache={};rows=[];output.mkdir(parents=True,exist_ok=True)
    for n,(proposal,selected_id) in enumerate(zip(proposals,selected_ids)):
        folder=output/f'case-{n:02d}';folder.mkdir(exist_ok=True)
        search_ids=proposal['frame_ids'] if search_range is None else [f['id'] for f in m['source_frames'] if search_range[0]<=f['time']<search_range[1] and f['id']!=proposal.get('reference_frame_id')]
        ids=list(dict.fromkeys([selected_id]+search_ids))
        if len(ids)>64:raise ValueError('Split long intervals before evaluating')
        packed=[];transforms={};alignment_rejected=[]
        for fid in ids:
            if fid not in cache:
                image=cv2.imread(str(record/byid[fid]['image']))
                if image is None:raise ValueError(f'Unreadable source {fid}')
                person=cv2.dilate(model(image).astype('uint8'),np.ones((9,9),np.uint8)).astype(bool)
                features=measure_features(image,m['config']['board'])
                person |= features['foreground']
                ink=features['ink']
                cache[fid]=(image,person,ink)
            image,person,ink=cache[fid]
            h,w=image.shape[:2]
            valid=np.ones((h,w),bool)
            transform=np.eye(2,3,dtype='float32')
            if packed:
                base=packed[0]
                transform=register_candidate(base['image'],image,base['person'],person)
                if transform is None:
                    alignment_rejected.append(fid);continue
                flags=cv2.WARP_INVERSE_MAP
                image=cv2.warpAffine(image,transform,(w,h),flags=cv2.INTER_LINEAR|flags)
                person=cv2.warpAffine(person.astype('uint8'),transform,(w,h),flags=cv2.INTER_NEAREST|flags,borderValue=1).astype(bool)
                ink=cv2.warpAffine(ink.astype('uint8'),transform,(w,h),flags=cv2.INTER_NEAREST|flags).astype(bool)
                valid=cv2.warpAffine(valid.astype('uint8'),transform,(w,h),flags=cv2.INTER_NEAREST|flags).astype(bool)
            transforms[fid]=transform.tolist()
            packed.append(dict(id=fid,image=image,person=person,ink=ink,valid=valid))
        h,w=packed[0]['image'].shape[:2];board=np.zeros((h,w),bool)
        roi=m['config']['roi'];x,y,rw,rh=roi;board[int(y*h):int((y+rh)*h),int(x*w):int((x+rw)*w)]=True
        result=recover_scene(packed,selected_id,board)
        cv2.imwrite(str(folder/'original.png'),packed[0]['image'])
        recovered=result.pop('image')
        cv2.imwrite(str(folder/'result.png'),recovered)
        unresolved=result.pop('unresolved');cv2.imwrite(str(folder/'unresolved.png'),unresolved.astype('uint8')*255)
        observed=cv2.cvtColor(recovered,cv2.COLOR_BGR2BGRA)
        observed[unresolved,3]=0
        cv2.imwrite(str(folder/'observed-board.png'),observed)
        np.save(folder/'witness-map.npy',result.pop('witnesses'))
        provenance=result.pop('provenance');np.save(folder/'source-map.npy',provenance)
        result.update(case=n,interval=[proposal['start'],proposal['end']],original_selected=selected_id,search_range=search_range,alignment_rejected=alignment_rejected,unresolved_board_fraction=float(unresolved.sum()/board.sum()),source_index=[f['id'] for f in packed],transforms=transforms)
        (folder/'provenance.json').write_text(json.dumps(result,indent=2));rows.append(result)
        print(n,result['status'],result['unresolved_board_fraction'],len(result['source_ids']),flush=True)
    (output/'results.json').write_text(json.dumps(dict(model_sha256=digest(model.model_path),record=str(record),frozen=str(frozen),conditions='Frozen same-state intervals; no outside reference/GT pixels; translation ECC registration; YOLO masks dilated 9px; two agreeing donors per copied pixel',cases=rows),indent=2))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><style>body{max-width:1400px;margin:24px auto;font:16px sans-serif}img{width:48%}</style><h1>재탐색·프레임 합성</h1>'+''.join(f'<h2>구간 {i}: {r["status"]}</h2><p>왼쪽 원본 · 오른쪽 관측 영역 합성. 투명 영역은 미관측이며 원본 유지 결과는 result.png에 별도 보존.</p><img src="case-{i:02d}/original.png"><img src="case-{i:02d}/observed-board.png">' for i,r in enumerate(rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('record','frozen','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--selected',action='append',required=True)
    p.add_argument('--same-state-range',help='Explicitly reviewed same-writing-state start,end; does not cross scene/erasure boundaries')
    a=p.parse_args();recover(a.record,a.frozen,a.out,a.selected,tuple(map(float,a.same_state_range.split(','))) if a.same_state_range else None)
