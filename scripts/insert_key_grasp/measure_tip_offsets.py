"""Measure uppermost mask pixels against existing estimated tip centers.
These are image measurements, not independently calibrated geometric truth.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

parser=argparse.ArgumentParser()
parser.add_argument('run',type=Path)
args=parser.parse_args()
rows=[]
for folder in sorted(args.run.glob('[0-9]*')):
    if not (folder/'tracking.json').exists(): continue
    data=json.loads((folder/'tracking.json').read_text())
    mask=np.array(Image.open(folder/'mask_2.png'))>0
    y,x=np.nonzero(mask)
    top=int(y.min())
    a=np.array([int(x[y==top].max()),top],float)
    b=np.array(data['left_tip']);c=np.array(data['midpoint'])
    centroid=np.array([x.mean(),y.mean()])
    rows.append({'frame':folder.name,'upper_x':a[0],'upper_y':a[1],
        'tip_center_dx':b[0]-a[0],'tip_center_dy':b[1]-a[1],
        'to_single_tip_center_px':float(np.linalg.norm(a-b)),
        'to_pair_center_px':float(np.linalg.norm(a-c)),
        'to_mask_centroid_px':float(np.linalg.norm(a-centroid))})
    if folder.name.startswith(('010_','013_')):
        image=Image.open(folder/'cam_left_wrist.png').convert('RGB'); draw=ImageDraw.Draw(image)
        draw.line([tuple(a),tuple(b)],fill='lime',width=2)
        draw.line([tuple(a),tuple(c)],fill='cyan',width=2)
        for p,color in [(a,'yellow'),(b,'lime'),(c,'cyan')]:
            u,v=p;draw.ellipse((u-4,v-4,u+4,v+4),outline=color,width=2)
        draw.text((10,12),folder.name,fill='white')
        draw.text((10,30),'A yellow: upper mask pixel',fill='yellow')
        draw.text((10,48),f'B green: single-tip midpoint; AB={np.linalg.norm(a-b):.2f}px',fill='lime')
        draw.text((10,66),f'C cyan: pair midpoint; AC={np.linalg.norm(a-c):.2f}px',fill='cyan')
        image.save(args.run/(folder.name+'_tip_measurement.png'))
if not rows: raise SystemExit('No masks with tracking results')
with (args.run/'tip_offset_measurements.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
values=np.array([r['to_single_tip_center_px'] for r in rows])
summary={'frames':len(rows),'mean_px':float(values.mean()),'std_px':float(values.std()),
    'min_px':float(values.min()),'max_px':float(values.max()),
    'median_offset_xy':[float(np.median([r[k] for r in rows])) for k in ('tip_center_dx','tip_center_dy')],
    'reference':'Existing contour-based tip estimates, not independent ground truth; uppermost row/rightmost pixel of left-finger mask.'}
(args.run/'tip_offset_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
