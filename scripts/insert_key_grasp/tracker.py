"""SAM2 streaming adapter. Run in tracker/.venv-sam2, isolated from Isaac Sim.

Uses the installed SAM2 video predictor's temporal memory. Appends normalized
frames to its inference state; no changes to the vendor repository.
"""
import contextlib
import os
SAM2_DEVICE = os.environ.get("SAM2_DEVICE", "cuda:0")
if SAM2_DEVICE == "cpu":
    # SAM2 also creates positional caches during construction.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
from pathlib import Path
import sys
import tempfile
import time
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from sam2.build_sam import build_sam2_video_predictor

ROOT = Path('/home/squirtle/Desktop/graduation_project/tracker')
torch.set_num_threads(4)

def fingertip(mask, side):
    contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError('Missing finger mask')
    contour = max(contours, key=cv2.contourArea)
    poly = cv2.approxPolyDP(contour, 3.5, True)[:,0,:].astype(float)
    h,w = mask.shape
    edges = []
    for a,b in zip(poly, np.roll(poly,-1,axis=0)):
        length = np.linalg.norm(b-a)
        mid = (a+b)/2
        # Fingertip end cap is a short, upper, non-image-border contour edge.
        if 12 <= length <= 85 and abs(b[1]-a[1]) >= abs(b[0]-a[0]) and min(a[1],b[1]) < h*.75 and 3 < mid[0] < w-4 and mid[1] > 3:
            edges.append((mid[1], mid, a,b))
    if not edges:
        # Near closure the cap and long inner edge become nearly collinear,
        # so polygon simplification erases their corner. Use the dense inner
        # boundary over the same ~38 px cap height seen at initialization.
        ys,xs=np.nonzero(mask)
        top=int(ys.min())
        boundary=[]
        for y in range(top, min(top+39,h)):
            row=np.flatnonzero(mask[y])
            if len(row): boundary.append([row.max() if side=='left' else row.min(),y])
        if len(boundary)<25: raise ValueError('Fingertip boundary is occluded')
        boundary=np.asarray(boundary,float)
        return boundary.mean(axis=0), [boundary[0].tolist(),boundary[-1].tolist()]
    top = min(e[0] for e in edges)
    upper = [e for e in edges if e[0] <= top + 60]
    _, mid,a,b = min(upper, key=lambda e:abs(e[1][0]-w/2))
    return mid, [a.tolist(),b.tolist()]

class Tracker:
    def __init__(self, predictor=None):
        self.device = torch.device(SAM2_DEVICE)
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('SAM2 CUDA is unavailable; use --sam2-device cpu for explicit CPU inference')
            torch.cuda.set_device(self.device)
        self.predictor = predictor or build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',
            str(ROOT/'checkpoints/sam2.1_hiera_tiny.pt'), device=str(self.device),
            apply_postprocessing=False, hydra_overrides_extra=['++model.fill_hole_area=0'])
        print(f'SAM2_DEVICE={self.predictor.device}', file=sys.stderr, flush=True)
        self.state = None
        self.index = -1
        self.reference = None

    @torch.inference_mode()
    def step(self, request):
        started = time.perf_counter()
        path = Path(request['image'])
        rgb = np.array(Image.open(path).convert('RGB'))
        h,w = rgb.shape[:2]
        if self.state is None:
            self.prompt = json.loads(Path(request['prompts']).read_text())
            if [w,h] != self.prompt['image_size']:
                raise ValueError('Prompt resolution mismatch')
            with tempfile.TemporaryDirectory() as folder:
                Image.fromarray(rgb).save(Path(folder)/'00000.jpg')
                self.state = self.predictor.init_state(folder, offload_video_to_cpu=True, offload_state_to_cpu=True)
            self.state['images'] = [self.state['images'][0]]
            for obj in self.prompt['objects']:
                self.predictor.add_new_points_or_box(self.state, frame_idx=0, obj_id=obj['id'],
                    points=obj['points'], labels=obj['labels'], box=obj['box'])
        else:
            resized = np.array(Image.fromarray(rgb).resize((self.predictor.image_size,)*2))
            tensor = torch.from_numpy(resized).permute(2,0,1).float()/255
            tensor = (tensor-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            self.state['images'].append(tensor)
            self.state['num_frames'] = len(self.state['images'])
        self.index += 1
        _, ids, logits = next(self.predictor.propagate_in_video(self.state,
            start_frame_idx=self.index, max_frame_num_to_track=0))
        masks = {int(i):(logits[n,0].cpu().numpy()>0) for n,i in enumerate(ids)}
        # CPU copies above synchronize CUDA before recording inference time.
        inference_seconds = time.perf_counter() - started
        out = Path(request['output']); out.mkdir(parents=True,exist_ok=True)
        for ident,mask in masks.items():
            Image.fromarray(mask.astype('uint8')*255).save(out/f'mask_{ident}.png')
        areas = {str(i):int(m.sum()) for i,m in masks.items()}
        if request.get('mode') == 'masks':
            # Each camera has independent temporal memory, sharing one GPU model.
            overlay = rgb.astype(float)
            for ident, color in [(1,[255,190,0]),(2,[0,230,100]),(3,[50,140,255])]:
                if ident in masks:
                    overlay[masks[ident]] = overlay[masks[ident]]*.6+np.array(color)*.4
            Image.fromarray(overlay.astype('uint8')).save(out/'masks_overlay.png')
            result = {'frame': self.index, 'areas': areas, 'sam2_device': str(self.device),
                      'inference_seconds': inference_seconds, 'stream': request.get('stream')}
            (out/'tracking.json').write_text(json.dumps(result,indent=2))
            return result
        if any(areas[str(i)] < (30 if i==1 else 250) for i in (1,2,3)):
            raise ValueError(f'Target mask lost: {areas}')
        # Transfer model-selected bow point via the key's principal-axis coordinates.
        yy,xx=np.nonzero(masks[1]); pts=np.column_stack([xx,yy]); center=pts.mean(0)
        cov=np.cov(pts.T); vals,vecs=np.linalg.eigh(cov); axis=vecs[:,-1]
        if self.reference is None:
            hint=np.diff(np.asarray(self.prompt['shaft_points_xy']),axis=0)[0]
            if axis@hint<0: axis=-axis
            normal=np.array([-axis[1],axis[0]])
            delta=np.array(self.prompt['grasp_point_xy'])-center
            self.reference={'axis':axis,'offset':np.array([delta@axis,delta@normal]),'scale':np.sqrt(vals[::-1])}
            receiver_delta=np.array(self.prompt.get('receiver_point_xy',self.prompt['grasp_point_xy']))-center
            self.reference['receiver_offset']=np.array([receiver_delta@axis,receiver_delta@normal])
        else:
            if axis@self.reference['axis']<0: axis=-axis
            self.reference['axis']=axis
        normal=np.array([-axis[1],axis[0]])
        scale=np.sqrt(vals[::-1])/self.reference['scale']
        offsets=self.reference['offset']*scale
        grasp=center+axis*offsets[0]+normal*offsets[1]
        # Keep the transferred grasp point inside the actual key foreground.
        grasp=pts[np.argmin(np.sum((pts-grasp)**2,axis=1))].astype(float)
        receiver_offsets=self.reference['receiver_offset']*scale
        receiver=center+axis*receiver_offsets[0]+normal*receiver_offsets[1]
        receiver=pts[np.argmin(np.sum((pts-receiver)**2,axis=1))].astype(float)
        left,le=fingertip(masks[2], 'left'); right,re=fingertip(masks[3], 'right')
        line=right-left; fraction=float((grasp-left)@line/(line@line))
        distance=float(abs(np.linalg.det(np.stack([line,grasp-left])))/np.linalg.norm(line))
        midpoint=(left+right)/2
        result={'frame':self.index,'areas':areas,'grasp':grasp.tolist(),'key_axis':axis.tolist(),
            'receiver_grasp':receiver.tolist(),
            'left_tip':left.tolist(),'right_tip':right.tolist(),'left_cap':le,'right_cap':re,
            'midpoint':midpoint.tolist(),'line_distance_px':distance,'segment_fraction':fraction,
            'midpoint_error_px':float(np.linalg.norm(midpoint-grasp)), 'key_bbox':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]}
        overlay=rgb.astype(float)
        for ident,color in [(1,[255,190,0]),(2,[0,230,100]),(3,[50,140,255])]:
            overlay[masks[ident]]=overlay[masks[ident]]*.6+np.array(color)*.4
        im=Image.fromarray(overlay.astype('uint8')); draw=ImageDraw.Draw(im)
        draw.line([tuple(left),tuple(right)],fill='cyan',width=2)
        for point,color in [(left,'lime'),(right,'cyan'),(grasp,'red'),(midpoint,'magenta')]:
            x,y=point; draw.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
        draw.text((8,8),f"line={distance:.1f}px center={result['midpoint_error_px']:.1f}px",fill='white')
        im.save(out/'overlay.png')
        result['sam2_device'] = str(self.predictor.device)
        result['timing_seconds'] = {
            'image_load_and_inference': inference_seconds,
            'geometry_and_artifacts': time.perf_counter() - started - inference_seconds,
        }
        if self.device.type == 'cuda':
            result['cuda_peak_allocated_mb'] = torch.cuda.max_memory_allocated(self.device) / 1024**2
        (out/'tracking.json').write_text(json.dumps(result,indent=2))
        return result

def main():
    with contextlib.redirect_stdout(sys.stderr):
        tracker=Tracker()
    streams = {'left_grasp': tracker}
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                request = json.loads(line)
                name = request.get('stream', 'left_grasp')
                if name not in streams:
                    streams[name] = Tracker(predictor=tracker.predictor)
                response=streams[name].step(request)
            print(json.dumps({'ok':True,'result':response}),flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'ok':False,'error':str(exc)}),flush=True)
if __name__=='__main__': main()
