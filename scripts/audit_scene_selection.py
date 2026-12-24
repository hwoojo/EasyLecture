"""Audit saved final scenes and equivalent alternatives with person segmentation.

This creates review artifacts. Model flags are not human ground truth, and the
script does not change app outputs or count pixel errors as scene accuracy.
"""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from easylecture.storage import digest
from easylecture.scene_validation import verify_scene_candidates
from easylecture.vision import crop
from segmentation_yolo import Yolo


def audit(records, output, pages_root=None):
    output.mkdir(parents=True, exist_ok=True)
    model = Yolo()
    cases = []
    for record in records:
        m = json.loads((record/'manifest.json').read_text())
        frames = {f['id']: f for f in m['source_frames']}
        if pages_root is not None:
            m['board_pages'] = []
            for path in sorted(pages_root.glob(record.name+'-*/*.candidates.json')):
                page = json.loads(path.read_text())['page']
                page['id'] = path.parent.name+'-'+page['id']
                m['board_pages'].append(page)
        for page in m.get('board_pages', []):
            case = dict(record=str(record), page_id=page['id'], start=page['start'], end=page['end'])
            selected = page['selected_frame_id']
            # Only alternatives already judged content-equivalent by OpenCV.
            ids = list(dict.fromkeys([selected]+page.get('content_equivalent_candidate_ids', [])))
            # Bound inference, retain the originally selected scene.
            ids = ids[:8]
            images = []
            candidates = []
            verification_inputs = []
            for fid in ids:
                f = frames[fid]
                image = cv2.imread(str(record/f['image']))
                if image is None:
                    raise ValueError(f"Unreadable frame: {record/f['image']}")
                person = model(image)
                roi = crop(person.astype('uint8'), m['config']['roi']).astype(bool)
                fraction = float(roi.mean())
                verification_inputs.append(dict(frame_id=fid,person_mask=roi,equivalent=True))
                candidates.append(dict(frame_id=fid, time=f['time'], person_roi_fraction=fraction))
                preview = image.copy()
                preview[person] = (preview[person]*.5+np.array([0,0,255])*.5).astype('uint8')
                images.append((fid, preview, fraction))
            # This is an experimental proposal, not an accepted replacement.
            proposed = min(candidates, key=lambda c:c['person_roi_fraction'])
            case.update(selected_frame_id=selected, proposed_frame_id=proposed['frame_id'], candidates=candidates,
                        verification=verify_scene_candidates(verification_inputs,selected),
                        human_label=None, missed_scene_label=None, duplicate_scene_label=None)
            sheet = Image.new('RGB',(960,300*((len(images)+1)//2)), 'white')
            draw = ImageDraw.Draw(sheet)
            for j,(fid,image,fraction) in enumerate(images):
                x,y=j%2*480,j//2*300
                sheet.paste(Image.fromarray(cv2.cvtColor(cv2.resize(image,(480,270)),cv2.COLOR_BGR2RGB)),(x,y+30))
                draw.text((x+5,y+5),f'{fid} person/ROI={fraction:.3f}'+(' SELECTED' if fid==selected else ''),fill='black')
            name=f'{record.name}-{page["id"]}.jpg'
            sheet.save(output/name)
            case['review_image']=name
            cases.append(case)
    result=dict(model=dict(path=str(model.model_path),sha256=digest(model.model_path)),
                conditions=dict(candidate_limit=8,selection='OpenCV content-equivalent candidates only',
                                measurement='person mask fraction inside configured board ROI',
                                caveat='person presence is not proof of writing occlusion; manual scene labels required; no miss/duplicate rate without annotated timeline'),cases=cases)
    (output/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps([dict(record=c['record'],page=c['page_id'],selected=c['selected_frame_id'],proposal=c['proposed_frame_id'],candidates=len(c['candidates'])) for c in cases],indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',type=Path,action='append',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--pages-root',type=Path,help='Saved comparison run containing per-page candidate files')
    a=p.parse_args()
    audit(a.record,a.out,a.pages_root)
