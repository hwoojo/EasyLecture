"""Replay frozen page observations with isolated deletion checks (no product changes)."""
from functools import lru_cache
from pathlib import Path
import argparse
import inspect
import json

import cv2
import numpy as np

from easylecture import pages
from easylecture.vision import Config, small


def replay(data, frames, config, manifest, source_detail, radius, contrast, corrections=None):
    source = inspect.getsource(pages.group_pages)
    # Change only the neighbourhood for blank/absence evidence, not the
    # neighbourhood used to rank A candidates or track additions.
    marker = '        near_ink=near(ink)'
    assert source.count(marker) == 1
    if radius != 1:
        source = source.replace(marker,
            f"        near_ink=cv2.dilate(ink.astype('uint8'),np.ones(({2*radius+1},{2*radius+1}),np.uint8)).astype(bool)")
        source = source.replace('visible & reference & ~near(ink)', 'visible & reference & ~near_ink')
        source = source.replace('pending_removed & visible & near(ink)', 'pending_removed & visible & near_ink')
    marker = '        if global_major or local is not None:'
    assert source.count(marker) == 1
    source = source.replace(marker, """        if global_major:
            corroborated=raw_support(pending_removed,pending_onset,i,aligned_detail,unpack,start,contrast) if contrast is not None else 0
            global_threshold=max(threshold,int(n*.002))
            events.append(dict(kind='global_probe',time=float(times[i]),onset=float(times[pending_onset]),
                               proposed=pending_loss,still_visible=corroborated,threshold=global_threshold))
            global_major=pending_loss-corroborated>=global_threshold
""" + marker)
    if corrections:
        marker = '    sample=np.linspace'
        assert source.count(marker)==1
        source=source.replace(marker, """    for i,shift in corrections.items():
        mat=np.float32([[1,0,-shift[0]],[0,1,-shift[1]]])
        for kind in ('ink','mask'):
            warped=cv2.warpAffine(unpack(kind,i).astype('uint8'),mat,(shape[1],shape[0]),
                                  flags=cv2.INTER_NEAREST,borderValue=int(kind=='mask'))
            data[kind][i]=np.packbits(warped)
        alignment_steps.append((i,i+1,mat))
""" + marker)
    namespace = dict(vars(pages), raw_support=raw_support, contrast=contrast, corrections=corrections)
    exec(compile(source, '<boundary ablation>', 'exec'), namespace)
    return namespace['group_pages'](frames,data,config,manifest['source']['duration'],
                                    manifest['analysis_metrics'],source_detail=source_detail)


def raw_support(loss, onset, end, detail, unpack, start, radius):
    """Count old-contrast pixels still visible at the same aligned position twice."""
    previous=range(max(start,onset-4),onset)
    if not previous or end-2<onset:
        return 0
    base=np.median([detail(j)[loss] for j in previous],axis=0)
    votes=np.abs(base)>=5
    for j in (end-2,end):
        visible=~unpack('mask',j)
        d=detail(j)
        if radius:
            kernel=np.ones((2*radius+1,2*radius+1),np.uint8)
            positive=cv2.dilate(np.where(visible,d,0),kernel)[loss]
            negative=cv2.erode(np.where(visible,d,0),kernel)[loss]
            current=np.where(base>=0,positive,negative)
        else:
            current=d[loss]
        votes &= visible[loss] & (current*base>=base**2*.55)
    return int(votes.sum())


CASES={
    'stanford': ('darmstadt-boundary-v2/stanford-current',2400),
    'erase-deep': ('darmstadt-boundary-v2/erase-deep',474),
    'erase-fast': ('darmstadt-boundary-v2/erase-fast',474),
    'wide-erase': ('boundary-ablation/accessmath-wide',635),
    'physics': ('boundary-validation/physics-cont-current',1234),
    'digital': ('boundary-validation/digital-control-current',900),
    'lecture06': ('boundary-validation/lecture06-current',775),
}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('cases',nargs='*',choices=tuple(CASES))
    args=ap.parse_args()
    out=Path('experiments/boundary-ablation')
    path=out/'replay.json'
    results=json.loads(path.read_text()) if path.exists() else {}
    for key in args.cases:
        directory,offset=CASES[key]
        root=Path('experiments')/directory
        m=json.loads((root/'manifest.json').read_text())
        c=Config(**m['config'])
        frames=m['source_frames']
        data=pages.observations(root,root,frames,c) if not m['ink_model'] else None
        if data is None:
            # Reuse the exact frozen LectureNet masks without running inference.
            chunks=sorted(next((root/'cache/page-observations').iterdir()).glob('features-*.npz'))
            with np.load(chunks[0]) as first:
                data=dict(shape=tuple(first['shape']))
            arrays=[]
            for chunk in chunks:
                with np.load(chunk) as a:
                    arrays.append({k:a[k] for k in ('ink','mask','sharp')})
            data.update({k:np.concatenate([a[k] for a in arrays]) for k in ('ink','mask','sharp')})
            assert len(data['ink'])==len(frames)

        @lru_cache(maxsize=32)
        def detail(i):
            im=cv2.imread(str(root/frames[i]['image']))
            g=cv2.cvtColor(small(im,c),cv2.COLOR_BGR2GRAY).astype('float32')
            return g-cv2.GaussianBlur(g,(0,0),2)

        variants={}
        conditions=[(1,None,None),(2,None,None),(3,None,None),(1,0,None),(1,2,None),(2,2,None)]
        if key=='stanford':
            measured=json.loads((out/'stanford-residual.json').read_text())
            corrections={int(x['id'][1:]):(x['dx'],x['dy']) for x in measured['matches']
                         if x['correlation']>=.75 and max(abs(x['dx']),abs(x['dy']))<12}
            conditions.extend([(1,None,corrections),(1,0,corrections)])
        for radius,contrast,corrections in conditions:
            r=replay(data,frames,c,m,detail,radius,contrast,corrections)
            fs={f['id']:f['time'] for f in frames}
            if radius==1 and contrast is None and not corrections:
                for attr in ('start','end','selected_frame_id','boundary_reason'):
                    assert [p[attr] for p in r['pages']]==[p[attr] for p in m['board_pages']], (key,attr)
            result=dict(pages=[dict(end=round(offset+p['end'],3),reason=p['boundary_reason'],
                                    selected=round(offset+fs[p['selected_frame_id']],3)) for p in r['pages']],
                        probes=[e for e in r['events'] if e['kind']=='global_probe'])
            variants[f'r{radius}-raw{contrast}'+('-residual' if corrections else '')]=result
            print(key,radius,contrast,result['pages'],[(round(offset+e['time'],2),e['proposed'],e['still_visible'],e['threshold']) for e in result['probes']][:5],flush=True)
        results[key]=variants
        path.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
