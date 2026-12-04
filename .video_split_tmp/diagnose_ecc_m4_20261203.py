# -*- coding: utf-8 -*-
"""只读批次输入，离线诊断初值敏感性；不生成生产或混合算法结果。"""
import sys
import json
import hashlib
import importlib.util
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/batch_baseline_ecc_20261203_185123'
REVIEW = OUT / 'review/ecc_failure_diagnosis_20261203'
assert REVIEW.parent.is_dir()
REVIEW.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / '.video_split_tmp/batch_ecc_dependencies'))
spec = importlib.util.spec_from_file_location('diag_experiment', ROOT / '.video_split_tmp/localization_comparison_1203_experiment.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
cv2.setNumThreads(1)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
video_info = next(v for v in load(OUT / 'summary.json')['videos'] if v['video'] == '42：50-43：50.mp4')
FOLDER = OUT / video_info['folder']
VIDEO = ROOT / 'babiao/1202' / video_info['video']
protected = list(FOLDER.rglob('*.json')) + list(FOLDER.rglob('*.jsonl')) + [VIDEO]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
before = {str(p.relative_to(ROOT)):sha(p) for p in protected}
rows = [r for r in map(json.loads,(FOLDER / 'per_frame_results.jsonl').open(encoding='utf-8')) if r['pid']=='M4']
audit = load(FOLDER / 'reference_anchor_audit.json')['M4']
cap = cv2.VideoCapture(str(VIDEO))
ok, first = cap.read()
assert ok
first_gray = cv2.cvtColor(first,cv2.COLOR_BGR2GRAY)
ref = {'radius':12,'anchor':np.array(audit['offset']),'template':E.patch(first_gray,audit['origin'],12).astype(np.float32)/255}

def run(g, seed):
    result = E.ecc(g,np.asarray(seed),ref)
    result['registration_ok'] = result['ok']
    try:
        result.update(E.appearance(g,result['xy'],ref))
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
        result.update(ok=False,appearance_error=str(exc))
    result['ok'] = bool(result['ok'] and result.get('template_rmse',np.inf)<24 and result.get('template_correlation',-1)>.88 and result.get('gradient_condition',np.inf)<30)
    result['seed'] = np.asarray(seed)
    return result

def imsave(p, im):
    cv2.imencode('.png',im)[1].tofile(str(p))

records = []
last_valid = np.asarray(rows[0]['ecc']['xy'])-ref['anchor']
failed_ids = [r['frame_id'] for r in rows if not r['ecc']['ok']]
offsets = [np.linalg.norm(np.array(r['box_seed'])-np.array([r['baseline_raw']['cx'],r['baseline_raw']['cy']])) for r in rows]
sample_ids = set([0,20,40,60,100,failed_ids[0],max(0,failed_ids[0]-1),failed_ids[-1],int(np.argmax(offsets))])
for fid in failed_ids[::max(1,len(failed_ids)//8)]:
    sample_ids.update([fid,max(0,fid-1),min(len(rows)-1,fid+1)])
images = {}
for fid,r in enumerate(rows):
    if fid == 0:
        im = first
    else:
        ok,im = cap.read()
        assert ok
    g = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    b = r['baseline_raw']
    base = np.array([b['cx'],b['cy']])
    box = np.array(b['box'])
    center = (box[:2]+box[2:])/2
    # 大ROI穷举相关匹配作为独立图像配准代理，不作为几何真值。
    left,top = np.round(center-35).astype(int)
    roi = g[top:top+71,left:left+71].astype(np.float32)/255
    scores = cv2.matchTemplate(roi,ref['template'],cv2.TM_CCOEFF_NORMED)
    _,peak,_,loc = cv2.minMaxLoc(scores)
    match_seed = np.array([left+loc[0]+12,top+loc[1]+12],dtype=float)
    results = {'box':run(g,r['box_seed']),'baseline':run(g,base),'previous_valid':run(g,last_valid),'wide_ncc':run(g,match_seed)}
    if results['previous_valid']['ok']:
        last_valid = np.asarray(results['previous_valid']['xy'])-ref['anchor']
    elif r['ecc']['ok']:
        last_valid = np.asarray(r['ecc']['xy'])-ref['anchor']
    rec = {'frame_id':fid,'time_s':r['time_s'],'original_ok':r['ecc']['ok'],'original_ecc':r['ecc'],'baseline_xy':base,'box':box,'box_center':center,'box_seed':r['box_seed'],'box_size':box[2:]-box[:2],'baseline_continuous':b['continuous'],'wide_ncc_peak':peak,'wide_ncc_seed':match_seed,'box_seed_minus_baseline':np.asarray(r['box_seed'])-base,'box_seed_minus_wide_ncc':np.asarray(r['box_seed'])-match_seed,'results':results}
    q = E.patch(g,match_seed,8)
    rec['image_proxy'] = {'mean_gray':float(q.mean()),'std_gray':float(q.std()),'laplacian_variance':float(cv2.Laplacian(q.astype(np.float32),cv2.CV_32F).var())}
    if fid in sample_ids:
        starts = [E.xfit(g,base,4,init=[0,0,a,a+np.pi/2,1.2,.5,.4,0,0],nfev=80) for a in (0,np.pi/4)]
        fit = min(starts,key=lambda x:x['gray_rmse'])
        rec['x_geometry_probe'] = fit
        images[fid] = im.copy()
    records.append(rec)
    if fid%200==0:
        print('诊断进度',fid,flush=True)
cap.release()


def stats(values):
    a=np.asarray(values,dtype=float)
    a=a[np.isfinite(a)]
    return {'n':len(a),'min':float(np.min(a)),'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'max':float(np.max(a)),'mean':float(np.mean(a))} if len(a) else {'n':0}

def gate_fail(e):
    gates=[]
    if e.get('ecc') is None: gates.append('opencv_exception')
    elif e['ecc']<=.85: gates.append('cc')
    if 'translation' in e and np.linalg.norm(e['translation'])>=7: gates.append('translation')
    for k,passed in [('template_rmse',lambda v:v<24),('template_correlation',lambda v:v>.88),('gradient_condition',lambda v:v<30)]:
        if k in e and not passed(e[k]): gates.append(k)
    return gates

summary = {'video':video_info['video'],'pid':'M4','frames':len(records),'original_failed':len(failed_ids),'reference':{k:v for k,v in audit.items() if k!='fits'},'original_fail_classes':dict(Counter('opencv_exception' if r['ecc'].get('ecc') is None else 'numeric_gate' for r in rows if not r['ecc']['ok'])),'seeds':{},'groups':{},'limitations':['无人工真值：baseline、wide NCC和X拟合都是诊断代理，不是真实中心；恢复仅指通过现有质量门。','previous_valid是独立顺序探针：优先更新本探针通过值，本探针失败时可从原ECC通过值重新锚定；不是纯无重置跟踪。','图像代理指标无法独立证明物理尺度、旋转、光照或模糊的唯一因果；未进行人工图像验收。','未修改生产代码、G2、原per_frame、metrics和原失败异常。']}
for name in ['box','baseline','previous_valid','wide_ncc']:
    failed_group=[r for r in records if not r['original_ok']]
    summary['seeds'][name]={'all_pass':sum(r['results'][name]['ok'] for r in records),'recovered_original_failures':sum(r['results'][name]['ok'] for r in failed_group),'still_fail_original_failures':sum(not r['results'][name]['ok'] for r in failed_group),'lost_original_successes':sum(not r['results'][name]['ok'] for r in records if r['original_ok']),'remaining_fail_gates_overlapping':dict(Counter(k for r in failed_group if not r['results'][name]['ok'] for k in gate_fail(r['results'][name]))),'cc':stats([r['results'][name].get('ecc',np.nan) or np.nan for r in failed_group]),'translation_norm_px':stats([np.linalg.norm(r['results'][name]['translation']) for r in failed_group if 'translation' in r['results'][name]]),'rmse':stats([r['results'][name].get('template_rmse',np.nan) for r in failed_group]),'correlation':stats([r['results'][name].get('template_correlation',np.nan) for r in failed_group])}
for label,subset in [('original_pass',[r for r in records if r['original_ok']]),('original_fail',[r for r in records if not r['original_ok']])]:
    summary['groups'][label]={
        'box_seed_distance_to_baseline_px':stats([np.linalg.norm(r['box_seed_minus_baseline']) for r in subset]),
        'box_seed_distance_to_wide_ncc_px':stats([np.linalg.norm(r['box_seed_minus_wide_ncc']) for r in subset]),
        'box_width_px':stats([r['box_size'][0] for r in subset]),'box_height_px':stats([r['box_size'][1] for r in subset]),
        'wide_ncc_peak':stats([r['wide_ncc_peak'] for r in subset]),
        **{key:stats([r['image_proxy'][key] for r in subset]) for key in ['mean_gray','std_gray','laplacian_variance']}}
summary['box_reproduction']={'original_pass_mask_exact':all(r['original_ok']==r['results']['box']['ok'] for r in records),'max_xy_abs_error_px':max(float(np.max(np.abs(np.array(r['original_ecc']['xy'])-r['results']['box']['xy']))) for r in records)}
summary['sample_geometry']=[{'frame_id':r['frame_id'],'original_ok':r['original_ok'],'fit_ok':r['x_geometry_probe']['ok'],'fit_xy':r['x_geometry_probe']['xy'],'baseline_distance_px':float(np.linalg.norm(r['x_geometry_probe']['xy']-r['baseline_xy'])),'box_seed_distance_px':float(np.linalg.norm(r['x_geometry_probe']['xy']-r['box_seed'])),'gray_rmse':r['x_geometry_probe']['gray_rmse'],'angle_sine':r['x_geometry_probe']['angle_sine']} for r in records if 'x_geometry_probe' in r]
after={str(p.relative_to(ROOT)):sha(p) for p in protected}
summary['integrity']={'all_unchanged':before==after,'count':len(before),'before_sha256':before,'changed':[k for k in before if before[k]!=after[k]]}
assert before==after
E.save(REVIEW / 'm4_seed_diagnosis_summary.json',summary)
with (REVIEW / 'm4_seed_diagnosis_per_frame.jsonl').open('w',encoding='utf-8') as f:
    for r in records: f.write(json.dumps(E.clean(r),ensure_ascii=False,allow_nan=False)+'\n')
# 原始裁片单独保存，注释图不替代未标记原图。
for fid,im in images.items():
    rec=records[fid]
    center=np.round(rec['box_center']).astype(int)
    x,y=center-[45,45]
    crop=im[y:y+91,x:x+91].copy()
    imsave(REVIEW / f'M4_f{fid:04}_raw_crop.png',crop)
    if fid in (0,failed_ids[0],int(np.argmax(offsets))): imsave(REVIEW / f'frame_{fid:04}_original.png',im)
    fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    axs[0].imshow(crop[:,:,::-1],interpolation='nearest')
    axs[0].set_title(f'M4 f{fid} t={fid/20:.2f}s 原ECC '+('PASS' if rec['original_ok'] else 'FAIL'))
    from matplotlib.patches import Rectangle
    bb=rec['box']
    axs[0].add_patch(Rectangle((bb[0]-x,bb[1]-y),bb[2]-bb[0],bb[3]-bb[1],fill=False,color='cyan',lw=1))
    points=[('box seed',rec['box_seed'],'orange','+'),('baseline',rec['baseline_xy'],'lime','+'),('原ECC（失败为暂定值）',rec['original_ecc']['xy'],'red','x'),('baseline seed ECC',rec['results']['baseline']['xy'],'blue','x'),('wide NCC seed ECC',rec['results']['wide_ncc']['xy'],'magenta','x')]
    for label,point,color,marker in points:
        axs[0].scatter(point[0]-x,point[1]-y,c=color,marker=marker,s=70,label=label)
    axs[0].legend(fontsize=6)
    axs[1].imshow(ref['template'],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
    axs[1].scatter(12,12,c='orange',marker='+',label='模板裁片中心')
    axs[1].scatter(12+ref['anchor'][0],12+ref['anchor'][1],c='red',marker='x',label='固定anchor')
    axs[1].set_title('f0固定25×25模板（非当前帧）')
    axs[1].legend(fontsize=7)
    axs[2].axis('off')
    info=[]
    for name,result in rec['results'].items():
        info.append(f'{name}: {"PASS" if result["ok"] else "FAIL"}\ncc={result.get("ecc")}\nRMSE={result.get("template_rmse",np.nan):.3f}\ncorr={result.get("template_correlation",np.nan):.4f}')
    axs[2].text(0,1,'\n'.join(info),va='top',fontsize=8)
    fig.suptitle('原图放大与独立种子探针；不把代理或PASS当作真实中心')
    fig.savefig(REVIEW / f'M4_f{fid:04}_comparison.png',dpi=150)
    plt.close(fig)
fig,axs=plt.subplots(4,1,figsize=(15,12),sharex=True,constrained_layout=True)
t=np.arange(len(records))/20
for j,label in enumerate(['box_seed_minus_baseline','box_seed_minus_wide_ncc']):
    axs[0].plot(t,[np.linalg.norm(r[label]) for r in records],label=label,lw=.8)
axs[0].set_ylabel('种子-代理距离 / px');axs[0].legend()
for name in ['box','baseline','previous_valid','wide_ncc']:
    axs[1].plot(t,[r['results'][name].get('ecc',np.nan) for r in records],label=name,lw=.6)
axs[1].set_ylabel('ECC cc');axs[1].legend()
for j in [0,1]: axs[2].plot(t,[r['box_size'][j] for r in records],label=['检测框宽','检测框高'][j],lw=.7)
axs[2].legend();axs[2].set_ylabel('检测框 / px')
for j,name in enumerate(['box','baseline','previous_valid','wide_ncc']):
    failed=[r['time_s'] for r in records if not r['results'][name]['ok']]
    axs[3].plot(failed,np.full(len(failed),j),'|',label=name)
axs[3].set_yticks(range(4),['box','baseline','previous_valid','wide_ncc']);axs[3].set_xlabel('视频时间 / s')
for ax in axs: ax.grid(alpha=.2)
fig.suptitle('42：50-43：50 / M4 全1200帧独立诊断（无真值）')
fig.savefig(REVIEW / 'M4_full_seed_diagnosis.png',dpi=150);plt.close(fig)
# 同一源图像，只替换初值，控制外观不变以检验初值因果。
cap = cv2.VideoCapture(str(VIDEO))
controlled = []
for fid in [20,21,40,220,221,518,1169]:
    cap.set(cv2.CAP_PROP_POS_FRAMES,fid)
    ok,im = cap.read()
    assert ok
    g = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    center_seed = np.asarray(rows[fid]['box_seed'])
    controlled.append({'frame_id':fid,'original_ok':rows[fid]['ecc']['ok'],'same_image_seed_only_x_sweep':[{'dx_px':dx,'result':run(g,center_seed+[dx,0])} for dx in [-3,-1.5,0,1.5,3]]})
cap.release()
E.save(REVIEW / 'm4_controlled_seed_sweep.json',controlled)
print(json.dumps(E.clean({k:v for k,v in summary.items() if k not in ['integrity','sample_geometry']}),ensure_ascii=False,indent=2),flush=True)
print('同图种子横向扫描',json.dumps(E.clean([{'frame_id':r['frame_id'],'probes':[{'dx':p['dx_px'],'ok':p['result']['ok'],'cc':p['result'].get('ecc')} for p in r['same_image_seed_only_x_sweep']]} for r in controlled]),ensure_ascii=False),flush=True)
