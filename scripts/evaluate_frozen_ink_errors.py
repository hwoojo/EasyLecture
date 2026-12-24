"""Re-score saved AccessMath snapshots; this does not rerun video inference."""
import sys,json
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from accessmath_evaluate import annotations,predicted_ink
root=Path('experiments/ab-refinement/current-evaluation')
rows=[]
for name,num in [('lecture01','01'),('lecture02-testing','02'),('lecture06-additional','06')]:
 evaluation=json.loads((root/name/'evaluation.json').read_text())
 gt,_=annotations(Path('datasets/accessmath/annotations/data/annotations')/f'AccessMath2015_lecture_{num}')
 byindex={k['index']:k for k in gt}
 for row in evaluation['rows']:
  k=byindex[row['gt_index']]
  for label in ('A','B'):
   image=cv2.imread(str(root/name/f"gt-{k['index']}-{label}.png"))
   for threshold in (10,20,30):
    p=predicted_ink(image,k['ink'].shape,threshold)&k['valid'];g=k['ink']&k['valid']
    kernel=np.ones((7,7),np.uint8)
    gn=cv2.dilate(g.astype('uint8'),kernel).astype(bool)
    pn=cv2.dilate(p.astype('uint8'),kernel).astype(bool)
    rows.append(dict(lecture=name,gt_index=k['index'],output={'A':'source','B':'restored'}[label],threshold=threshold,false_positive_pixels=int((p&~gn).sum()),false_negative_pixels=int((g&~pn).sum()),predicted_pixels=int(p.sum()),gt_pixels=int(g.sum())))
summary=[]
for name in sorted({r['lecture'] for r in rows}):
 for output in ('source','restored'):
  for threshold in (10,20,30):
   rr=[r for r in rows if r['lecture']==name and r['output']==output and r['threshold']==threshold]
   totals={key:sum(r[key] for r in rr) for key in ('false_positive_pixels','false_negative_pixels','predicted_pixels','gt_pixels')}
   summary.append(dict(lecture=name,output=output,threshold=threshold,snapshots=len(rr),**totals,precision=1-totals['false_positive_pixels']/max(totals['predicted_pixels'],1),recall=1-totals['false_negative_pixels']/max(totals['gt_pixels'],1)))
out=Path('experiments/detection-errors');out.mkdir(exist_ok=True)
(out/'baseline.json').write_text(json.dumps(dict(conditions={'input':'frozen current-evaluation snapshots; no fresh video inference','truth':'AccessMath keyframe ink masks; annotated invalid regions excluded','tolerance_pixels':3,'prediction':'OpenCV blackhat 31x31 ellipse, thresholds 10/20/30','limitation':'pixel ink errors, not OCR word errors or temporal page boundary errors; completed pages can include later writing'},summary=summary,rows=rows),indent=2))
for s in summary:
 if s['threshold']==20: print(s)
