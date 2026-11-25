"""Create a stage-by-stage GIF and contact sheet from a completed/partial run."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw

parser=argparse.ArgumentParser()
parser.add_argument('run',type=Path)
args=parser.parse_args()
folders=sorted(p for p in args.run.iterdir() if p.is_dir() and (p/'cam_head.png').exists())
if not folders: raise SystemExit('No tracked frames found')
frames=[]
for folder in folders:
    head=Image.open(folder/'cam_head.png').convert('RGB')
    wrist_path=next(p for p in (folder/'right_handover_annotation.png',folder/'overlay.png',folder/'cam_right_wrist.png') if p.exists())
    wrist=Image.open(wrist_path).convert('RGB')
    canvas=Image.new('RGB',(1280,510),(20,20,20))
    canvas.paste(head,(0,30));canvas.paste(wrist,(640,30))
    ImageDraw.Draw(canvas).text((12,8),folder.name+' | head RGB / '+wrist_path.name,fill='white')
    frames.append(canvas)
frames[0].save(args.run/'stages.gif',save_all=True,append_images=frames[1:],duration=700,loop=0)
selected=[0,max(0,len(frames)-6),len(frames)-1]
sheet=Image.new('RGB',(1280,510*3))
for row,index in enumerate(selected):sheet.paste(frames[index],(0,row*510))
sheet.save(args.run/'summary.jpg')
prompt_path=args.run/'prompts.json'
if not prompt_path.exists():
    prompt_path=Path(__file__).parent/'prompts.json'
prompt=json.loads(prompt_path.read_text())
initial=Image.open(folders[0]/'cam_left_wrist.png').convert('RGB')
draw=ImageDraw.Draw(initial)
draw.rectangle(prompt['key_bbox_xyxy'],outline='yellow',width=2)
x,y=prompt['grasp_point_xy'];draw.ellipse((x-5,y-5,x+5,y+5),outline='red',width=2)
a,b=prompt['shaft_points_xy'];draw.line([tuple(a),tuple(b)],fill='cyan',width=3)
dx,dy=b[0]-a[0],b[1]-a[1];length=(dx*dx+dy*dy)**.5
vx,vy=-dy/length*35,dx/length*35
draw.line([(x-vx,y-vy),(x+vx,y+vy)],fill='red',width=2)
draw.text((8,8),'Yellow: key bbox; red: grasp/closing axis; cyan: shaft',fill='white')
initial.save(args.run/'model_annotation.png')
print(args.run/'stages.gif')
