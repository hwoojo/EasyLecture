"""Measure residual shift of an unobstructed upper-board crop after existing alignment."""
import json
from pathlib import Path

import cv2
import numpy as np

root=Path('experiments/darmstadt-boundary-v2/stanford-current')
out=Path('experiments/boundary-ablation')
m=json.loads((root/'manifest.json').read_text())
steps=[]
epoch=0
frames=m['source_frames']
lookup={f['time']:i for i,f in enumerate(frames)}
for e in sorted(m['page_events'],key=lambda e:e['time']):
    if e['kind']=='camera_or_scene_change':
        epoch=lookup[e['time']]
    elif e['kind']=='analysis_camera_alignment':
        steps.append((epoch,lookup[e['time']],np.float32(e['transform'])))

def aligned(i):
    im=cv2.imread(str(root/frames[i]['image']))
    for epoch,j,mat in steps:
        if epoch<=i<j:
            im=cv2.warpAffine(im,mat,(640,360))
    return im

def detail(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('float32')
    return gray-cv2.GaussianBlur(gray,(0,0),2)

x,y,w,h=400,48,127,88
d=12
reference=aligned(17)
template=detail(reference)[y:y+h,x:x+w]
rows=[]
for i in range(9,len(frames)):
    im=aligned(i)
    search=detail(im)[y-d:y+h+d,x-d:x+w+d]
    response=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
    _,score,_,(xx,yy)=cv2.minMaxLoc(response)
    rows.append(dict(id=frames[i]['id'],time=round(frames[i]['time']+2400,4),dx=xx-d,dy=yy-d,correlation=round(score,4)))
(out/'stanford-residual.json').write_text(json.dumps(dict(crop=[x,y,w,h],reference=frames[17]['time']+2400,matches=rows),indent=2)+'\n')
canvas=np.zeros((170,768,3),np.uint8)+245
for k,i in enumerate((17,23,28,40)):
    im=aligned(i)
    crop=im[y-d:y+h+d,x-d:x+w+d].copy()
    row=rows[i-9]
    dx,dy=row['dx'],row['dy']
    cv2.rectangle(crop,(d,d),(d+w,d+h),(35,160,255),1)
    cv2.rectangle(crop,(d+dx,d+dy),(d+dx+w,d+dy+h),(25,160,20),1)
    canvas[25:,k*192:(k+1)*192]=cv2.resize(crop,(192,145))
    cv2.putText(canvas,f'{row["time"]:.2f}s dx={dx} dy={dy}',(k*192+3,17),0,.48,(15,15,15),1,cv2.LINE_AA)
cv2.imwrite(str(out/'stanford-residual.jpg'),canvas)
print(rows)
