import json,cv2,numpy as np
from pathlib import Path
root=Path('experiments/boundary-validation')
for case,offset,checks in [('physics-cont',1234,[([307,97,323,105],50.44,54.08),([66,0,84,7],71.24,73.84),([346,0,369,8],90.48,93.08)]),('digital-control',900,[([571,235,581,245],10.4,13)])]:
 p=root/f'{case}-current';m=json.loads((p/'manifest.json').read_text())
 rows=[]
 for (x,y,x2,y2),a,b in checks:
  row=[]
  for t in (a-1,a,b,b+2):
   f=min(m['source_frames'],key=lambda f:abs(f['time']-t))
   im=cv2.imread(str(p/f['image'])); h,w=im.shape[:2]; ox,oy,ww,hh=m['config']['roi']; im=im[int(h*oy):int(h*(oy+hh)),int(w*ox):int(w*(ox+ww))]
   xl,yt=max(0,x-20),max(0,y-12); aimg=im[yt:y2+13,xl:x2+20].copy()
   cv2.rectangle(aimg,(x-xl,y-yt),(x2-xl,y2-yt),(0,190,255),1)
   tile=np.full((125,240,3),248,np.uint8);tile[20:]=cv2.resize(aimg,(240,105));cv2.putText(tile,f'{offset+f["time"]:.2f}s',(4,16),0,.5,(0,0,0),1)
   row.append(tile)
  rows.append(np.hstack(row))
 cv2.imwrite(str(root/f'{case}-loss-crops.jpg'),np.vstack(rows))
