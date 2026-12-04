import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]; O=R/'output/localization_comparison_1203'
rows=[json.loads(l) for l in (O/'per_frame_results.jsonl').open(encoding='utf-8')]
cal={}
for r in map(json.loads,(R/'output/marker/marker_cam_01/displacement.jsonl').open(encoding='utf-8')):
 cal.setdefault(r['pid'],float(r['mm_per_px']))
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']; plt.rcParams['axes.unicode_minus']=False
series={}
for pid in ['M1','M2','M3','M4']:
 rr=sorted([r for r in rows if r['pid']==pid],key=lambda r:r['frame_id']); assert len(rr)==2400
 t=np.array([r['time_s'] for r in rr]); a=np.array([r['baseline']['xy'] for r in rr]); b=np.array([r['methods']['fixed_ecc']['xy'] for r in rr]); a=(a-a[0])*cal[pid]; b=(b-b[0])*cal[pid]; series[pid]=(t,a,b)
def draw(ax,pid,axis,interval=None):
 t,a,b=series[pid]; mask=np.ones(len(t),bool) if interval is None else (t>=interval[0])&(t<=interval[1]); ax.plot(t[mask],a[mask,axis],color='#d97706',lw=1,alpha=.85,label='当前主线'); ax.plot(t[mask],b[mask,axis],color='#1764bd',lw=1,alpha=.9,label='固定模板 ECC'); ax.set_title(f'{pid} · '+('水平 dx' if axis==0 else '竖向 dy')+(f' · {interval[0]}–{interval[1]}s' if interval else '')); ax.set_xlabel('视频时间 / s'); ax.set_ylabel('相对各自首帧位移 / mm'); ax.grid(alpha=.22); ax.legend(fontsize=8)
fig,axes=plt.subplots(4,2,figsize=(18,14),constrained_layout=True)
for i,pid in enumerate(series):
 for k in range(2): draw(axes[i,k],pid,k)
fig.suptitle('主线 vs 固定模板 ECC：全程原始时移曲线\n各自首帧归零；同一目标共用现有 mm/px；不滤波、不删降级点；并非真值对照',fontsize=15)
p=O/'displacement_comparison_full.png'; assert not p.exists(); fig.savefig(p,dpi=160); plt.close(fig)
events=[('M3',(3.5,4.6)),('M1',(5.5,6.6)),('M1',(7.4,8.4)),('M4',(15.5,16.7)),('M3',(22,24.5)),('M3',(55.5,58.5))]
fig,axes=plt.subplots(6,2,figsize=(18,19),constrained_layout=True)
for i,(pid,iv) in enumerate(events):
 for k in range(2): draw(axes[i,k],pid,k,iv)
fig.suptitle('已知异常与最大分歧时段放大\n位移均相对全视频各自首帧，局部不重新归零；曲线连接逐帧采样点，不做平滑',fontsize=15)
p=O/'displacement_comparison_zoom.png'; assert not p.exists(); fig.savefig(p,dpi=160); plt.close(fig)
stats={}
for pid,(t,a,b) in series.items():
 d=b-a; stats[pid]={'mm_per_px':cal[pid],'samples':len(t),'dx_difference_rms_mm':float(np.sqrt(np.mean(d[:,0]**2))),'dy_difference_rms_mm':float(np.sqrt(np.mean(d[:,1]**2))),'dy_difference_abs_max_mm':float(abs(d[:,1]).max())}
p=O/'displacement_curve_data.json'; assert not p.exists(); p.write_text(json.dumps({'definition':'baseline and ECC each referenced to its own first frame; same existing mm_per_px; raw unfiltered coordinates','stats':stats,'series':{pid:{'t_s':t.tolist(),'baseline_dx_mm':a[:,0].tolist(),'baseline_dy_mm':a[:,1].tolist(),'ecc_dx_mm':b[:,0].tolist(),'ecc_dy_mm':b[:,1].tolist()} for pid,(t,a,b) in series.items()}},ensure_ascii=False),encoding='utf-8')
from PIL import Image
for name in ['displacement_comparison_full.png','displacement_comparison_zoom.png']:
 with Image.open(O/name) as im: im.verify()
print(json.dumps(stats,ensure_ascii=False,indent=2)); print('PLOTS VERIFIED')
