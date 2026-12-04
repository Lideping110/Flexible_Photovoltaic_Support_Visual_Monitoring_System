import sys,json
from pathlib import Path
import cv2,numpy as np,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from marker_subpixel_tracker.features import structure_tensor_lambda_min,predict_anchor,local_peaks
from marker_subpixel_tracker.detector import crop_box
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
rows={r['frame_id']:r for r in map(json.loads,(ROOT/'output/marker/marker_cam_01/displacement.jsonl').open(encoding='utf-8')) if r['pid']=='M3'}
cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))['marker']['localization']
cap=cv2.VideoCapture(str(ROOT/'babiao/1202/04：50-06：50.mp4')); data=[]
for fid in range(83):
 ok,frame=cap.read(); assert ok
 if fid not in (81,82): continue
 r=rows[fid]; roi,(ox,oy)=crop_box(frame,np.array(r['box'],dtype=np.float32)); gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY); z=structure_tensor_lambda_min(gray,cfg.get('structure_sigma',1.5)); anchor=predict_anchor(rows[80]['box'],[rows[80]['cx'],rows[80]['cy']],r['box'])-np.array([ox,oy]); h,w=z.shape; radius=int(min(cfg.get('win_max',20),max(3,cfg.get('win_ratio',.25)*min(w,h)))); x1,x2=max(0,int(anchor[0])-radius),min(w,int(anchor[0])+radius+1); y1,y2=max(0,int(anchor[1])-radius),min(h,int(anchor[1])+radius+1); gy,gx=np.unravel_index(np.argmax(z),z.shape); wy,wx=np.unravel_index(np.argmax(z[y1:y2,x1:x2]),(y2-y1,x2-x1)); wx+=x1; wy+=y1; sx,sy=int(r['cx']-ox),int(r['cy']-oy); peaks=local_peaks(z[y1:y2,x1:x2],cfg.get('min_lambda_min',5000),cfg.get('min_spacing',5)); stats={'frame_id':fid,'time_s':r['ts'],'roi_origin':[int(ox),int(oy)],'roi_shape':list(z.shape),'output':{'xy':[r['cx'],r['cy']],'response':float(z[sy,sx]),'rank_pixels':int(np.sum(z>z[sy,sx]))+1},'global_peak':{'xy':[int(gx+ox),int(gy+oy)],'response':float(z[gy,gx])},'window_peak':{'xy':[int(wx+ox),int(wy+oy)],'response':float(z[wy,wx])},'anchor_xy':(anchor+np.array([ox,oy])).tolist(),'window_radius_px':radius,'window_peaks':[[float(v),int(x+x1+ox),int(y+y1+oy)] for v,x,y in peaks]}; data.append((roi,z,stats,(x1,y1,x2,y2),(ox,oy)))
cap.release()
fig,axes=plt.subplots(2,3,figsize=(16,10),constrained_layout=True); vmax=max(z.max() for _,z,*_ in data)
for row,(roi,z,s,win,origin) in enumerate(data):
 ox,oy=origin; h,w=z.shape; ext=(ox-.5,ox+w-.5,oy+h-.5,oy-.5); x1,y1,x2,y2=win
 for col in range(3):
  ax=axes[row,col]
  if col==0: ax.imshow(cv2.cvtColor(roi,cv2.COLOR_BGR2RGB),extent=ext,interpolation='nearest'); title='原始检测框裁剪'
  else:
   im=ax.imshow(z,extent=ext,cmap='inferno',vmin=0,vmax=vmax,interpolation='nearest'); title='响应热力图：完整检测框' if col==1 else '响应热力图：中心局部放大'
   if col==1: fig.colorbar(im,ax=ax,shrink=.8,label='结构张量最小特征值 λmin（未归一化）')
  ax.plot(*s['output']['xy'],'+',color='#00e5ff',ms=17,mew=2,label='实际输出／整数种子')
  ax.plot(*s['global_peak']['xy'],'s',color='#43ff65',fillstyle='none',ms=14,mew=1.8,label='检测框全局最高峰')
  ax.plot(*s['window_peak']['xy'],'o',color='#ff43ef',fillstyle='none',ms=11,mew=1.8,label='搜索窗最高峰')
  ax.plot(*s['anchor_xy'],'x',color='#ffffff',ms=9,mew=2,label='预测锚点')
  ax.add_patch(Rectangle((ox+x1-.5,oy+y1-.5),x2-x1,y2-y1,fill=False,edgecolor='#40a9ff',ls='--',lw=1.5))
  if col==2:
   sx,sy=s['output']['xy']; ax.set_xlim(sx-5.5,sx+7.5); ax.set_ylim(sy+7.5,sy-5.5)
   for yy in range(max(0,int(sy-oy)-5),min(h,int(sy-oy)+8)):
    for xx in range(max(0,int(sx-ox)-5),min(w,int(sx-ox)+8)):
     ax.text(xx+ox,yy+oy,f'{z[yy,xx]/1000:.0f}',ha='center',va='center',fontsize=6,color='white' if z[yy,xx]<vmax*.55 else 'black')
   title+='（格内数字 ×1000）'
  ax.set_title(f"{s['time_s']:.2f}s · frame {s['frame_id']}\n{title}"); ax.set_xlabel('全图 x / px'); ax.set_ylabel('全图 y / px')
  if col==0: ax.legend(loc='upper left',fontsize=8,facecolor='#333333',labelcolor='white',framealpha=.85)
fig.suptitle('M3 4.05s / 4.10s 定位响应核查\n蓝虚线：实际锚点搜索窗；两帧共同线性色标；仅离线诊断，未修改主代码',fontsize=15)
out=ROOT/'output/M3_4s_response_heatmap.png'; assert not out.exists(); fig.savefig(out,dpi=160); plt.close(fig)
js=ROOT/'output/M3_4s_response_heatmap_data.json'; assert not js.exists(); js.write_text(json.dumps([s for _,_,s,_,_ in data],ensure_ascii=False,indent=2),encoding='utf-8')
from PIL import Image
with Image.open(out) as image: image.verify()
print(json.dumps([s for _,_,s,_,_ in data],ensure_ascii=False,indent=2)); print('SAVED',out)
