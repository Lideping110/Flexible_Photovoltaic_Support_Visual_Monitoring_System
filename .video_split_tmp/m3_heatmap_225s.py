import sys,json
from pathlib import Path
import cv2,numpy as np,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from marker_subpixel_tracker.features import structure_tensor_lambda_min,predict_anchor,local_peaks,refine_subpixel
from marker_subpixel_tracker.detector import crop_box
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
load=lambda folder:{r['frame_id']:r for r in map(json.loads,(ROOT/'output/marker'/folder/'displacement.jsonl').open(encoding='utf-8')) if r['pid']=='M3'}
old=load('marker_cam_01_pre_fix_1203'); new=load('marker_cam_01'); cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))['marker']['localization']
cap=cv2.VideoCapture(str(ROOT/'babiao/1202/04：50-06：50.mp4')); data=[]
for fid in range(452):
 ok,frame=cap.read(); assert ok
 if fid not in (450,451): continue
 r=old[fid]; prev=old[fid-1]; roi,(ox,oy)=crop_box(frame,np.array(r['box'],dtype=np.float32)); gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY); z=structure_tensor_lambda_min(gray,cfg.get('structure_sigma',1.5)); anchor=predict_anchor(prev['box'],[prev['cx'],prev['cy']],r['box']); local=anchor-[ox,oy]; h,w=z.shape; rad=int(min(cfg.get('win_max',20),max(3,cfg.get('win_ratio',.25)*min(w,h)))); x1,x2=max(0,int(local[0])-rad),min(w,int(local[0])+rad+1); y1,y2=max(0,int(local[1])-rad),min(h,int(local[1])+rad+1); peaks=local_peaks(z[y1:y2,x1:x2],cfg.get('min_lambda_min',5000),cfg.get('min_spacing',5)); peak=min(peaks,key=lambda p:np.hypot(p[1]+x1-local[0],p[2]+y1-local[1])); seed=np.array([peak[1]+x1,peak[2]+y1],dtype=np.float32); refined=refine_subpixel(gray,[seed],cfg.get('subpixel_window',5))[0]+[ox,oy]; gy,gx=np.unravel_index(np.argmax(z),z.shape); wy,wx=np.unravel_index(np.argmax(z[y1:y2,x1:x2]),(y2-y1,x2-x1)); s={'frame_id':fid,'time_s':r['ts'],'old_anchor':anchor.tolist(),'selected_seed':(seed+[ox,oy]).tolist(),'single_seed_refined':refined.tolist(),'old_output':[r['cx'],r['cy']],'fixed_output':[new[fid]['cx'],new[fid]['cy']],'global_peak':[int(gx+ox),int(gy+oy)],'window_peak':[int(wx+x1+ox),int(wy+y1+oy)],'anchor_to_fixed_px':float(np.linalg.norm(anchor-[new[fid]['cx'],new[fid]['cy']])),'anchor_to_single_refined_px':float(np.linalg.norm(anchor-refined))}; data.append((roi,z,s,(x1,y1,x2,y2),(ox,oy)))
cap.release(); fig,axes=plt.subplots(2,3,figsize=(17,11),constrained_layout=True); vmax=max(d[1].max() for d in data)
for row,(roi,z,s,win,origin) in enumerate(data):
 ox,oy=origin; h,w=z.shape; ext=(ox-.5,ox+w-.5,oy+h-.5,oy-.5); x1,y1,x2,y2=win
 for col in range(3):
  ax=axes[row,col]
  if col==0: ax.imshow(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),extent=ext,interpolation='nearest')
  else:
   im=ax.imshow(z,extent=ext,cmap='inferno',vmin=0,vmax=vmax,interpolation='nearest')
   if col==1: fig.colorbar(im,ax=ax,shrink=.8,label='λmin 响应（未归一化）')
  for key,marker,color,size,label in [('global_peak','s','#43ff65',15,'全框最高峰'),('window_peak','o','#ff43ef',12,'旧搜索窗最高峰'),('selected_seed','D','#ffb000',10,'旧选中整数种子'),('old_anchor','x','white',12,'旧流程预测锚点'),('old_output','+','#00e5ff',18,'旧最终输出'),('fixed_output','*','#ff4545',13,'修复后测量')]:
   xy=s[key]; ax.plot(*xy,marker=marker,color=color,ms=size,mew=1.8,linestyle='None',markerfacecolor='none' if marker in ['s','o','D'] else color,label=label)
  ax.add_patch(Rectangle((ox+x1-.5,oy+y1-.5),x2-x1,y2-y1,fill=False,edgecolor='#40a9ff',ls='--'))
  if col==2:
   sx,sy=s['selected_seed']; ax.set_xlim(sx-4.5,sx+6.5); ax.set_ylim(sy+6.5,sy-4.5)
   for yy in range(max(0,int(sy-oy)-4),min(h,int(sy-oy)+7)):
    for xx in range(max(0,int(sx-ox)-4),min(w,int(sx-ox)+7)):
     ax.text(xx+ox,yy+oy,f'{z[yy,xx]/1000:.0f}',ha='center',va='center',fontsize=6,color='white' if z[yy,xx]<vmax*.55 else 'black')
  ax.set_title(f"{s['time_s']:.2f}s · frame {s['frame_id']}\n"+['原图与定位点','完整响应热力图','局部放大（格内数字 ×1000）'][col]); ax.set_xlabel('全图 x / px'); ax.set_ylabel('全图 y / px')
  if col==0: ax.legend(loc='upper left',fontsize=8,facecolor='#333333',labelcolor='white',framealpha=.85)
fig.suptitle('M3 22.50s / 22.55s：旧预测锚点、失败种子与修复后测量\n白×是旧流程预测，不是真值；红星是修复后图像测量，不是人工真值；蓝虚线为旧搜索窗',fontsize=15)
out=ROOT/'output/M3_225s_response_heatmap.png'; assert not out.exists(); fig.savefig(out,dpi=160); plt.close(fig)
js=ROOT/'output/M3_225s_response_heatmap_data.json'; assert not js.exists(); js.write_text(json.dumps([d[2] for d in data],ensure_ascii=False,indent=2),encoding='utf-8')
from PIL import Image
with Image.open(out) as im: im.verify()
print(json.dumps([d[2] for d in data],ensure_ascii=False,indent=2))
