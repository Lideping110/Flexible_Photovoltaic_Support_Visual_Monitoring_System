"""Read actual main outputs only; audit initialized targets and create four group plots."""
import json
import math
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/main_all_video_dy_1203_20261204_141558'
DEST = OUT / 'grouped_dy'
DEST.mkdir(exist_ok=False)
summary = json.loads((OUT / 'summary.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'axes.unicode_minus':False,'path.simplify':False})
audit = {'real_main_runs':30,'source_frames':summary['source_frames'],'displacement_rows':summary['displacement_rows'],'protected_unchanged':summary['protected_unchanged'],'groups':{},'videos':[]}
for group in ['back','back2','front','front2']:
    items = [v for v in summary['videos'] if Path(v['folder']).parts[0] == group]
    loaded=[]
    for item in items:
        folder=OUT/item['folder']
        camera=folder/'main_output/marker/marker_cam_01'
        state=json.loads((camera/'init/init_state.json').read_text(encoding='utf-8'))
        pids=[t['pid'] for t in state['targets']]
        rows=[json.loads(s) for s in (camera/'displacement.jsonl').read_text(encoding='utf-8').splitlines() if s]
        keys=[(r['frame_id'],r['pid']) for r in rows]
        expected={(i,p) for i in range(item['source_frames']) for p in pids}
        missing=expected-set(keys)
        extra=set(keys)-expected
        nulls=[{'frame_id':r['frame_id'],'pid':r['pid'],'source':r['source']} for r in rows if r.get('cum_dy_mm') is None or not math.isfinite(r['cum_dy_mm'])]
        templates=[]
        for pid in pids:
            npy=camera/'init'/f'ecc_fixed_{pid}.npy'
            png=npy.with_suffix('.png')
            arr=np.load(npy,allow_pickle=False)
            preview=cv2.imdecode(np.fromfile(png,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
            assert preview is not None and np.array_equal(preview,np.rint(arr*255).astype(np.uint8))
            templates.append(pid)
        result={'video':item['video'],'initialized_pids':pids,'source_frames':item['source_frames'],'records':len(rows),'missing_initialized_target_frames':len(missing),'extra':len(extra),'duplicate':len(keys)-len(set(keys)),'nonfinite_dy':nulls,'templates_npy_png_verified':templates,'source_counts':dict(Counter(r['source'] for r in rows))}
        assert not missing and not extra and len(keys)==len(set(keys))
        audit['videos'].append(result)
        loaded.append((item,pids,rows))
    columns=sorted({p for _,pids,_ in loaded for p in pids})
    fig,axes=plt.subplots(len(items),len(columns),figsize=(6.1*len(columns),3*len(items)+1.5),dpi=150,squeeze=False)
    for i,(item,pids,rows) in enumerate(loaded):
        for j,pid in enumerate(columns):
            ax=axes[i,j]
            selected=sorted([r for r in rows if r['pid']==pid],key=lambda r:r['frame_id'])
            t=[r['ts'] for r in selected]
            y=[r['cum_dy_mm'] if r.get('cum_dy_mm') is not None else np.nan for r in selected]
            ax.plot(t,y,color='#c83336',lw=.7)
            for q,color,marker in [('degraded','#d08800','x'),('held','#744bb0','s')]:
                points=[r for r in selected if r.get('quality')==q and r.get('cum_dy_mm') is not None]
                ax.scatter([r['ts'] for r in points],[r['cum_dy_mm'] for r in points],c=color,marker=marker,s=20,zorder=4)
            nulls=[r for r in selected if r.get('cum_dy_mm') is None]
            if nulls:
                ax.text(.02,.95,f'初始化无毫米零点：{len(nulls)}帧（未填补）',transform=ax.transAxes,fontsize=8,va='top',color='#9b6200')
            ax.set_title(f"{Path(item['video']).name} | {pid}",fontsize=9)
            ax.set_xlabel('视频相对时间 (s)',fontsize=8)
            ax.set_ylabel('累计 dy (mm)',fontsize=8)
            ax.grid(alpha=.23)
            ax.axhline(0,color='#999999',lw=.4)
            ax.tick_params(labelsize=8)
    fig.suptitle(f'{group} · {len(items)}段视频 · 当前 main.py 累计 dy 时移曲线\n原始逐帧数据，不滤波、不插值；各目标相对自身初始化位置',fontsize=16,y=.995)
    fig.legend(handles=[Line2D([0],[0],color='#c83336',label='主线累计 dy'),Line2D([0],[0],marker='x',color='#d08800',linestyle='None',label='降级'),Line2D([0],[0],marker='s',color='#744bb0',linestyle='None',label='保持')],loc='upper center',bbox_to_anchor=(.5,.96),ncol=3)
    fig.tight_layout(rect=(0,0,1,.93))
    path=DEST/f'{group}_dy_overview.png'
    fig.savefig(path,facecolor='white')
    plt.close(fig)
    img=cv2.imread(str(path)); assert img is not None
    audit['groups'][group]={'video_count':len(items),'pids_plotted':columns,'image':str(path),'image_size':[img.shape[1],img.shape[0]],'records':sum(len(x[2]) for x in loaded)}
audit['missing_initialized_target_frames']=sum(x['missing_initialized_target_frames'] for x in audit['videos'])
audit['nonfinite_dy_count']=sum(len(x['nonfinite_dy']) for x in audit['videos'])
audit['note']='按init_state已初始化目标核查，不假定每段四目标；无人工标注，不能证明图像中不存在未检目标。旧summary固定四目标计数只作原始记录，本报告为修正后的完整性口径。'
(DEST/'validation.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in audit.items() if k!='videos'},ensure_ascii=False,indent=2))
