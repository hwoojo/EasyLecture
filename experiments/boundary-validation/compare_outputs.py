import json,cv2,numpy as np,sys
from pathlib import Path
sys.path.insert(0,'scripts')
from accessmath_evaluate import predicted_ink,score
root=Path('experiments/boundary-validation')
def sheet(name,rows,w=280,h=170):
 canvas=np.full((h*len(rows),w*max(map(len,rows)),3),247,np.uint8)
 for j,row in enumerate(rows):
  for i,(label,img) in enumerate(row):
   x,y=i*w,j*h
   canvas[y+22:y+h,x:x+w]=cv2.resize(img,(w,h-22))
   cv2.putText(canvas,label,(x+4,y+15),0,.46,(15,15,15),1,cv2.LINE_AA)
 cv2.imwrite(str(root/name),canvas)
def record(p):
 m=json.loads((p/'manifest.json').read_text())
 return m,{f['id']:f for f in m['source_frames']}
res={}
for case,offset in [('physics-cont',1234),('digital-control',900),('lecture06',775)]:
 ps=[root/f'{case}-{v}' for v in ('baseline','current')]
 (a,fs),(b,ns)=map(record,ps)
 assert a['config']==b['config'] and a['source']['sha256']==b['source']['sha256']
 res[case]={tag:[dict(start=offset+p['start'],end=offset+p['end'],selected=offset+ff[p['selected_frame_id']]['time'],reason=p['boundary_reason']) for p in m['board_pages']] for tag,m,ff in [('before',a,fs),('after',b,ns)]}
 times=sorted({p['end'] for m in (a,b) for p in m['board_pages'] if p['end']<m['source']['duration']})
 rows=[]
 for t in times or (0,15,45):
  rr=[]
  for d in (-2,-.5,1.5,4):
   f=min(fs.values(),key=lambda f:abs(f['time']-t-d))
   rr.append((f'{offset+f["time"]:.2f}s',cv2.imread(str(ps[0]/f['image']))))
  rows.append(rr)
 sheet(f'{case}-source.jpg',rows)
(root/'generalization.json').write_text(json.dumps(res,indent=2)+'\n')
r=root/'b-natural'
orig=Path('experiments/ab-refinement/unseen-lecture06')
record_m,fs=record(orig)
frozen=json.loads(Path('experiments/segmentation-holdout/frozen/frozen-inputs.json').read_text())
print(frozen.keys())
for p in frozen['proposals']:print(p['start'],p['end'],p['reference_frame_id'])
rj=json.loads((r/'results.json').read_text())['cases'][1]
page=json.loads((r/'unseen-lecture06-01/p00000.candidates.json').read_text())['page']
fid=page['selected_frame_id'];refid=frozen['proposals'][1]['reference_frame_id']
a=cv2.imread(str(orig/fs[fid]['image'])); b=cv2.imread(str(r/'unseen-lecture06-01/p00000.png')); ref=cv2.imread(str(orig/fs[refid]['image']))
H,W=a.shape[:2]
valid=np.zeros((H,W),bool); valid[365:850,1140:1400]=True
truth=predicted_ink(ref,(H,W),10)&valid
s={n:score(predicted_ink(im,(H,W),10),truth,valid) for n,im in [('A',a),('B',b)]}
print(s)
sheet('b-recovered-detail.jpg',[[('A: selected source',a[365:850,1140:1400]),('B: partial reconstruction',b[365:850,1140:1400]),('Outside reference',ref[365:850,1140:1400])]],w=260,h=507)
(root/'b-local-scores.json').write_text(json.dumps(dict(crop_xyxy=[1140,365,1400,850],anchor=fid,reference=refid,scores=s),indent=2)+'\n')
