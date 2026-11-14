from pathlib import Path
import sys,inspect,json
import cv2,numpy as np
from lecture2doc.pages import group_pages,observations,overlapping_writing
from lecture2doc.vision import Config
root=Path('experiments/darmstadt-boundary-v2/stanford-current')
out=Path('experiments/boundary-validation')
m=json.loads((root/'manifest.json').read_text())
fs=m['source_frames']; c=Config(**m['config'])
data=observations(root,root,fs,c); h,w=data['shape']
raw=lambda k,i:np.unpackbits(data[k][i],count=h*w).reshape((h,w)).astype(bool)
def geometry(i):
    mat=np.float32(m['analysis_metrics'][i]['camera']['transform'])
    warp=lambda x,mat=mat,border=0:cv2.warpAffine(x.astype('uint8'),mat,(w,h),flags=cv2.INTER_NEAREST,borderValue=border).astype(bool)
    am,bm=raw('mask',i-1),raw('mask',i); a=raw('ink',i-1)&~am; b=raw('ink',i)&~bm
    shifted=warp(a);valid=~warp(np.zeros_like(a),border=1)
    common=~(warp(am,border=1)|bm)
    x=shifted&common; y=b&common; kernel=np.ones((3,3),np.uint8)
    near=lambda a:cv2.dilate(a.astype('uint8'),kernel)>0
    return dict(shift=mat.tolist(),old_in_view=shifted.sum()/max(1,a.sum()),new_in_common_view=(b&valid).sum()/max(1,b.sum()),
                old_matches_new=(x&near(y)).sum()/max(1,x.sum()),new_matches_old=(y&near(x)).sum()/max(1,y.sum()))
captures={}
line=inspect.getsourcelines(group_pages)[1]+next(i for i,l in enumerate(inspect.getsourcelines(group_pages)[0]) if 'if global_major or local' in l)
def trace(frame,event,arg):
 if event=='call':return trace if frame.f_code==group_pages.__code__ else None
 if event=='line' and frame.f_lineno==line and frame.f_locals['global_major'] and not captures:
    l=frame.f_locals; captures.update(loss=l['pending_removed'].copy(),steps=l['alignment_steps'],i=l['i'],onset=l['pending_onset'])
 return trace
def detail(i):
 im=cv2.imread(str(root/fs[i]['image'])); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('float32');return g-cv2.GaussianBlur(g,(0,0),2)
sys.settrace(trace)
res=group_pages(fs,data,c,m['source']['duration'],m['analysis_metrics'],source_detail=detail)
sys.settrace(None)
assert [p['selected_frame_id'] for p in res['pages']]==[p['selected_frame_id'] for p in m['board_pages']]
def read(i):return cv2.imread(str(root/fs[i]['image']))
def aligned(i,img):
 for epoch,step_idx,step in captures['steps']:
    if epoch<=i<step_idx:img=cv2.warpAffine(img,step,(w,h),flags=cv2.INTER_NEAREST)
 return img
def montage(name,rows):
 canvas=np.full((199*len(rows),960,3),248,np.uint8)
 for j,row in enumerate(rows):
  for k,(label,img) in enumerate(row):
   x,y=k*320,j*199
   canvas[y+20:y+197,x:x+320]=cv2.resize(img,(320,177))
   cv2.putText(canvas,label,(x+4,y+15),0,.45,(0,0,0),1,cv2.LINE_AA)
 cv2.imwrite(str(out/name),canvas)
rows=[]
for i in [17,28,40]:
 im=aligned(i,read(i)); ink=aligned(i,raw('ink',i).astype('uint8')).astype(bool); mask=aligned(i,raw('mask',i).astype('uint8')).astype(bool)
 loss=captures['loss']; mixed=im.copy(); mixed[loss]=(30,60,255)
 display=np.full_like(im,248);display[mask]=(176,176,176);display[ink&~mask]=(15,90,30);display[loss&(mask|~ink)]=(60,60,245)
 t=2400+fs[i]['time'];rows.append([(f'{t:.2f}s source aligned',im),('Global loss vote in red',mixed),('Observed ink / foreground / loss',display)])
montage('stanford-global-loss.jpg',rows)
cache=root/m['board_pages'][2]['terminal_ink_mask']
q=json.loads(cache.with_name('p00002.candidates.json').read_text())
ranks={x['source_frame_id']:dict(rank=j+1,**x) for j,x in enumerate(sorted(q['candidates'],key=lambda x:x['score'],reverse=True))}
rows=[]
for i in (17,40,52):
 im=read(i);fg=raw('mask',i); ink=raw('ink',i); shown=im.copy(); shown[fg]=(shown[fg].astype(float)*.55+np.array([30,80,230])*.45).astype('uint8'); shown[ink&~fg]=(15,125,0)
 rr=next(p for p in m['page_reconstructions'] if p['source_frame_ids']==[fs[i]['id']]) if i in (17,52) else None
 b=cv2.imread(str(root/rr['image'])) if rr else im
 rows.append([(f'{2400+fs[i]["time"]:.2f}s '+('A' if rr else 'comparison source'),im),(rr['reason'] if rr else 'Source repeated for comparison',b),('Ink green / foreground orange',shown)])
montage('stanford-a-b.jpg',rows)
payload=dict(geometry={str(fs[i]['time']+2400):geometry(i) for i in (8,9,44)},
    first_global_loss=dict(onset=fs[captures['onset']]['time']+2400,confirmed=fs[captures['i']]['time']+2400,pixels=int(captures['loss'].sum())),
    page3_candidates={fs[i]['id']:ranks[fs[i]['id']] for i in (38,40,42,52)},
    B=[dict(id=p['id'],reason=b['reason'],rgb_identical=np.array_equal(read(int(p['selected_frame_id'][1:])),cv2.imread(str(root/b['image'])))) for p,b in zip(m['board_pages'],m['page_reconstructions'])])
(out/'stanford-diagnostics.json').write_text(json.dumps(payload,indent=2)+'\n')
print(json.dumps(payload,indent=2))
