# -*- coding: utf-8 -*-
"""全量离线初值验证；仅创建新实验目录，不改生产或旧结果。"""
import os
os.environ.pop('PYTHONPATH', None)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
import json, time, hashlib, subprocess, importlib.util, html
from pathlib import Path
from datetime import datetime
from collections import Counter
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'output/batch_baseline_ecc_20261203_185123'
sys.path.insert(0, str(ROOT/'.video_split_tmp/batch_ecc_dependencies'))
spec = importlib.util.spec_from_file_location('seed_experiment', ROOT/'.video_split_tmp/localization_comparison_1203_experiment.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
cv2.setNumThreads(1)
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'axes.unicode_minus':False})
METHODS = ['original','box','baseline','previous','ncc','cascade']
COLORS = ['#777777','#2166ac','#a6611a','#7b3294','#008b8b','#d73027']
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
def save(p, obj):
    p.write_text(json.dumps(E.clean(obj),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''): h.update(data)
    return h.hexdigest()
def stats(a): return E.stats(a)
def finite(v):
    try: return bool(np.isfinite(v))
    except TypeError: return False

def run(g, seed, ref):
    start=time.perf_counter()
    e=E.ecc(g,np.asarray(seed,dtype=float),ref)
    e['registration_ok']=e['ok']
    try: e.update(E.appearance(g,e['xy'],ref))
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc: e.update(ok=False,appearance_error=str(exc))
    e['ok']=bool(e['ok'] and e.get('template_rmse',np.inf)<24 and e.get('template_correlation',-1)>.88 and e.get('gradient_condition',np.inf)<30)
    e['elapsed_ms']=(time.perf_counter()-start)*1000
    e['seed']=np.asarray(seed,dtype=float)
    e['failed_gates']=[]
    if not e['registration_ok']: e['failed_gates'].append('registration')
    for key,test in [('template_rmse',lambda v:v<24),('template_correlation',lambda v:v>.88),('gradient_condition',lambda v:v<30)]:
        if not test(e.get(key,np.inf if key!='template_correlation' else -1)): e['failed_gates'].append(key)
    return e

def ncc(g, box, ref):
    start=time.perf_counter()
    center=(np.asarray(box[:2])+box[2:])/2
    left,top=np.round(center-35).astype(int)
    inside=bool(left>=0 and top>=0 and left+71<=g.shape[1] and top+71<=g.shape[0])
    if not inside:
        return {'ok':False,'xy':center+ref['anchor'],'seed':center,'elapsed_ms':(time.perf_counter()-start)*1000,'failed_gates':['roi_bounds'],'ncc_peak':None}
    roi=g[top:top+71,left:left+71].astype(np.float32)/255
    scores=cv2.matchTemplate(roi,ref['template'],cv2.TM_CCOEFF_NORMED)
    _,peak,_,loc=cv2.minMaxLoc(scores)
    seed=np.array([left+loc[0]+12,top+loc[1]+12],dtype=float)
    coarse_ms=(time.perf_counter()-start)*1000
    e=run(g,seed,ref)
    e.update(ncc_peak=peak,ncc_ms=coarse_ms,ecc_ms=e['elapsed_ms'],roi=[int(left),int(top),71,71])
    e['elapsed_ms']=(time.perf_counter()-start)*1000
    return e

def fallback(g,b,prevb,last,ref):
    start=time.perf_counter()
    xy=np.array([b['cx'],b['cy']])+ref['anchor']
    gates={'continuous':bool(b.get('continuous')),'finite':all(finite(b.get(k)) for k in ['cx','cy','raw_track_id','mm_per_px']), 'same_raw_id':prevb is not None and b.get('raw_track_id')==prevb.get('raw_track_id'),'inside_box':bool(b['box'][0]<=b['cx']<=b['box'][2] and b['box'][1]<=b['cy']<=b['box'][3])}
    appearance=E.appearance(g,xy,ref)
    gates['appearance']=bool(appearance['template_rmse']<24 and appearance['template_correlation']>.88 and appearance['gradient_condition']<30)
    fit=E.xfit(g,np.array([b['cx'],b['cy']]),4,nfev=60)
    gates['image_geometry']=bool(fit['ok'] and np.linalg.norm(fit['xy']-xy)<1.5)
    switch_residual=None
    if last is not None and prevb is not None:
        expected=last+np.array([b['cx']-prevb['cx'],b['cy']-prevb['cy']])
        switch_residual=float(np.linalg.norm(xy-expected))
    gates['switch']=switch_residual is not None and switch_residual<1.5
    return {'ok':all(gates.values()),'xy':xy,'gates':gates,'appearance':appearance,'geometry':fit,'switch_residual_px':switch_residual,'elapsed_ms':(time.perf_counter()-start)*1000,'fixed_offset':ref['anchor'],'local_pair_bias':None}

def intervals(rr,name):
    out=[]; start=None
    for i,r in enumerate(rr):
        if not r['results'][name]['ok'] and start is None: start=i
        if start is not None and (r['results'][name]['ok'] or i==len(rr)-1):
            end=i-1 if r['results'][name]['ok'] else i
            out.append({'start_fid':start,'end_fid':end,'frames':end-start+1,'start_s':rr[start]['time_s'],'end_s':rr[end]['time_s']}); start=None
    return out

def method_metrics(rr,name):
    passed=[r for r in rr if r['results'][name]['ok']]
    paired=[r for r in passed if r['results']['original']['ok']]
    errors=[np.linalg.norm(np.asarray(r['results'][name]['xy'])-r['results']['original']['xy']) for r in paired]
    return {'frames':len(rr),'pass':len(passed),'pass_ratio':len(passed)/len(rr),'first_valid_frame':passed[0]['frame_id'] if passed else None,'first_valid_time_s':passed[0]['time_s'] if passed else None,'recovered_old_fail':sum(not r['results']['original']['ok'] for r in passed),'lost_old_pass':sum(r['results']['original']['ok'] and not r['results'][name]['ok'] for r in rr),'rejection_intervals':intervals(rr,name),'healthy_xy_difference_px':stats(errors),'healthy_xy_gt_0_1px':sum(v>.1 for v in errors),'healthy_xy_gt_0_5px':sum(v>.5 for v in errors),'healthy_xy_gt_1px':sum(v>1 for v in errors),'elapsed_ms':stats([r['results'][name].get('elapsed_ms',np.nan) for r in rr]),'total_ms':sum(r['results'][name].get('elapsed_ms',0) for r in rr),'cc':stats([r['results'][name].get('ecc') or np.nan for r in passed]),'rmse':stats([r['results'][name].get('template_rmse',np.nan) for r in passed]),'corr':stats([r['results'][name].get('template_correlation',np.nan) for r in passed]),'failed_gates':dict(Counter(gate for r in rr if not r['results'][name]['ok'] for gate in r['results'][name].get('failed_gates',[])))}

def plot_target(ax,rr,pid,title):
    t=[r['time_s'] for r in rr]
    for j,(name,color) in enumerate(zip(METHODS,COLORS)):
        y=[r['dy_px'][name] for r in rr]
        ax.plot(t,y,color=color,lw=.65,label=name,alpha=.9)
        fail=[r['time_s'] for r in rr if not r['results'][name]['ok']]
        ax.plot(fail,[.015+j*.018]*len(fail),'|',color=color,markersize=3,transform=ax.get_xaxis_transform())
    ax.set_title(title+' / '+pid,fontsize=8); ax.set_ylabel('dy / px'); ax.grid(alpha=.2)


def synthetic(g,refs,audit):
    records=[]
    shifts=[(-2,-2),(-2,0),(-1.5,1.5),(-.5,-.5),(0,0),(.5,.5),(1.5,-1.5),(2,0),(0,2),(2,2)]
    for pid,ref in refs.items():
        origin=np.array(audit[pid]['origin'])
        crop=E.patch(g,origin,50).astype(np.uint8)
        local=dict(ref)
        zero=run(crop,[50,50],local)
        for dx,dy in shifts:
            shifted=cv2.warpAffine(crop,np.array([[1,0,dx],[0,1,dy]],np.float32),(101,101),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
            for perturb in [0,1.5,3]:
                result=run(shifted,np.array([50,50])+[perturb,0],local)
                error=np.asarray(result['xy'])-np.asarray(zero['xy'])-[dx,dy]
                records.append({'pid':pid,'dx':dx,'dy':dy,'seed_perturb_x':perturb,'ok':result['ok'],'relative_error_px':error,'norm_error_px':float(np.linalg.norm(error)),'result':result})
    return records


def process(v,out):
    folder=OLD/v['folder']; dest=out/Path(v['video']).stem; dest.mkdir(exist_ok=False)
    video=ROOT/'babiao/1202'/v['video']; source=v['source']; n=source['decoded_frames']; fps=source['fps']; w=source['width']; h=source['height']
    rows=[json.loads(line) for line in (folder/'per_frame_results.jsonl').open(encoding='utf-8')]
    baseline=folder/'main_output/marker/marker_cam_01/displacement.jsonl'
    assert digest(baseline)==v['baseline_sha256'], '旧baseline来源hash不一致'
    base_rows=[json.loads(line) for line in baseline.open(encoding='utf-8')]
    base_lookup={(r['frame_id'],r['pid']):r for r in base_rows}
    assert len(base_lookup)==len(rows)==n*4
    lookup={(r['frame_id'],r['pid']):r for r in rows}; pids=sorted({r['pid'] for r in rows})
    assert len(lookup)==n*4 and pids==['M1','M2','M3','M4']
    audit=load(folder/'reference_anchor_audit.json')
    cap=cv2.VideoCapture(str(video)); ok,first=cap.read(); assert ok
    first_g=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY)
    refs={}; prev={}; prev_lost={}; template_check={}
    for pid in pids:
        a=audit[pid]; assert a['ok'] and a['frames'][0]==0
        template=E.patch(first_g,a['origin'],12).astype(np.float32)/255
        png=cv2.imdecode(np.fromfile(str(folder/f'{pid}_fixed_reference.png'),dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        assert np.array_equal(np.round(template*255).astype(np.uint8),png)
        refs[pid]={'radius':12,'template':template,'anchor':np.array(a['offset'])}
        np.save(dest/f'{pid}_template_exact.npy',template)
        prev[pid]=np.array(a['origin']); prev_lost[pid]=False
        template_check[pid]={'source':str(folder/f'{pid}_fixed_reference.png'),'source_sha256':digest(folder/f'{pid}_fixed_reference.png'),'reconstructed_round_png_exact':True,'float_sha256':hashlib.sha256(template.tobytes()).hexdigest(),'origin':a['origin'],'anchor_offset':a['offset'],'first_reference':a['anchor']}
    save(dest/'reference_manifest.json',template_check)
    synthetic_rows=synthetic(first_g,refs,audit); save(dest/'synthetic_translation.json',synthetic_rows)
    command=['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'baseline_vs_cascade_h264.mp4')]
    save(dest/'encoding_command.json',command)
    records={p:[] for p in pids}; count=0; last_cascade={p:None for p in pids}; previous_b={p:None for p in pids}
    with (dest/'encoder.log').open('w',encoding='utf-8') as log,(dest/'per_frame_results.jsonl').open('w',encoding='utf-8') as stream:
        encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log,cwd=ROOT)
        try:
            while True:
                if count==0: img=first
                else:
                    ok,img=cap.read()
                    if not ok: break
                fid=count; count+=1; g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
                for pid in pids:
                    old=lookup[(fid,pid)]; b=old['baseline_raw']; assert b==base_lookup[(fid,pid)]
                    ref=refs[pid]; base=np.array([b['cx'],b['cy']]); box=np.array(b['box'])
                    results={'original':old['ecc'],'box':run(g,old['box_seed'],ref),'baseline':run(g,base,ref)}
                    # 失锁后一帧用自己的box重捕获；绝不读取其他方法的PASS轨迹。
                    previous_seed=old['box_seed'] if prev_lost[pid] else prev[pid]
                    result=run(g,previous_seed,ref); result['seed_mode']='box_reacquire' if prev_lost[pid] else ('origin' if fid==0 else 'self_previous_pass')
                    if result['ok']: prev[pid]=np.asarray(result['xy'])-ref['anchor']
                    prev_lost[pid]=not result['ok']; results['previous']=result
                    results['ncc']=ncc(g,box,ref)
                    fallback_result=None
                    if results['box']['ok']:
                        cascade=dict(results['box']); cascade['stage']='box'
                    elif results['ncc']['ok']:
                        cascade=dict(results['ncc']); cascade['stage']='ncc_retry'; cascade['elapsed_ms']+=results['box']['elapsed_ms']
                    else:
                        fallback_result=fallback(g,b,previous_b[pid],last_cascade[pid],ref)
                        cascade=dict(fallback_result); cascade['stage']='baseline_fallback' if cascade['ok'] else 'FAIL'; cascade['elapsed_ms']+=results['box']['elapsed_ms']+results['ncc']['elapsed_ms']
                    results['cascade']=cascade
                    if cascade['ok']: last_cascade[pid]=np.asarray(cascade['xy'])
                    else: last_cascade[pid]=None
                    previous_b[pid]=b
                    origin_y=float(audit[pid]['anchor'][1])
                    dy={name:float(np.asarray(e['xy'])[1]-origin_y) if e['ok'] else np.nan for name,e in results.items()}
                    rec={'frame_id':fid,'time_s':fid/fps,'pid':pid,'baseline_raw':b,'results':results,'fallback_event':fallback_result,'dy_px':dy,'common_reference_xy':audit[pid]['anchor']}
                    stream.write(json.dumps(E.clean(rec),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'); records[pid].append(rec)
                    cv2.drawMarker(img,tuple(np.round(base).astype(int)),(0,180,0),cv2.MARKER_CROSS,17,1,cv2.LINE_AA)
                    if cascade['ok']: cv2.drawMarker(img,tuple(np.round(cascade['xy']).astype(int)),(0,0,255),cv2.MARKER_TILTED_CROSS,15,1,cv2.LINE_AA)
                    center=np.round((box[:2]+box[2:])/2).astype(int)
                    E.put(img,f'{pid} {cascade["stage"]} '+('PASS' if cascade['ok'] else 'FAIL'),(max(2,int(center[0])-45),max(55,int(center[1])-25)),(0,0,255),.43)
                E.put(img,f'f{fid}/{n-1} t={fid/fps:.2f}s | baseline GREEN + | cascade RED x | NO GROUND TRUTH',(10,25),scale=.55)
                encoder.stdin.write(img.tobytes())
                if fid%600==0: print(f'{v["video"]} {fid}/{n}',flush=True)
        finally:
            cap.release(); encoder.stdin.close(); code=encoder.wait()
    assert count==n and code==0
    validation=decode(dest/'baseline_vs_cascade_h264.mp4')
    probe=load_probe(dest/'baseline_vs_cascade_h264.mp4')
    assert validation['decoded_frames']==n and validation['width']==w and validation['height']==h and abs(validation['fps']-fps)<1e-4 and probe['streams'][0]['codec_name']=='h264'
    validation.update(source_decoded_frames=count,ffprobe=probe)
    save(dest/'video_validation.json',validation)
    fig,axs=plt.subplots(4,1,figsize=(16,13),constrained_layout=True)
    metrics={}
    for ax,pid in zip(axs,pids):
        rr=records[pid]; plot_target(ax,rr,pid,v['video']); ax.legend(fontsize=7,ncol=6); ax.set_xlabel('视频时间 / s')
        metrics[pid]={name:method_metrics(rr,name) for name in METHODS}
        metrics[pid]['box_reproduction']={'mask_mismatches':sum(r['results']['box']['ok']!=r['results']['original']['ok'] for r in rr),'max_xy_abs_error_px':max(float(np.max(np.abs(np.asarray(r['results']['box']['xy'])-r['results']['original']['xy']))) for r in rr)}
        metrics[pid]['cascade_stages']=dict(Counter(r['results']['cascade']['stage'] for r in rr))
        metrics[pid]['previous_seed_modes']=dict(Counter(r['results']['previous']['seed_mode'] for r in rr))
        metrics[pid]['fallback_events']=[{'frame_id':r['frame_id'],'event':r['fallback_event']} for r in rr if r['fallback_event'] is not None]
    fig.suptitle('同模板同门限；共同几何首参考；仅dy，FAIL断线+底部rug；质量PASS不是精度')
    fig.savefig(dest/'dy_all_methods.png',dpi=135); plt.close(fig)
    save(dest/'metrics.json',metrics)
    result={'video':v['video'],'folder':dest.name,'source_decoded_frames':count,'target_frames':n*4,'metrics':metrics,'synthetic_cases':len(synthetic_rows),'synthetic_error_by_perturb':{str(p):{'pass':sum(r['ok'] for r in synthetic_rows if r['seed_perturb_x']==p),'norm_error_px':stats([r['norm_error_px'] for r in synthetic_rows if r['seed_perturb_x']==p and r['ok']])} for p in [0,1.5,3]},'source_baseline_sha256':digest(baseline)}
    save(dest/'validation.json',result)
    # 总览只保留轻量曲线，原始坐标已逐帧落盘。
    curves={p:[{'time_s':r['time_s'],'dy_px':r['dy_px'],'results':{name:{'ok':r['results'][name]['ok']} for name in METHODS}} for r in records[p]] for p in pids}
    return result,curves

def decode(p):
    cap=cv2.VideoCapture(str(p)); assert cap.isOpened()
    data={'fps':cap.get(5),'width':int(cap.get(3)),'height':int(cap.get(4))}; count=0
    while True:
        ok,img=cap.read()
        if not ok: break
        assert img.shape[:2]==(data['height'],data['width']); count+=1
    cap.release(); data['decoded_frames']=count; return data

def load_probe(p):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames','-of','json',str(p)]))

def main():
    summary_old=load(OLD/'summary.json'); videos=summary_old['videos']; assert len(videos)==12
    out=ROOT/'output'/('ecc_seed_validation_20261204_'+datetime.now().strftime('%H%M%S')); assert out.parent.is_dir(); out.mkdir(exist_ok=False)
    print('OUTPUT',out,flush=True)
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').split('\0')
    protected={ROOT/p for p in tracked if p and (ROOT/p).is_file()}
    protected.update(p for p in OLD.rglob('*') if p.is_file() and p.suffix.lower() in ['.json','.jsonl','.yaml','.yml','.png','.npy'])
    protected.update(ROOT/'babiao/1202'/v['video'] for v in videos)
    protected.update([Path(__file__),ROOT/'.video_split_tmp/localization_comparison_1203_experiment.py',ROOT/'.video_split_tmp/batch_baseline_ecc_1203.py'])
    for pat in ['*.yaml','*.yml']:
        protected.update(ROOT.glob(pat))
    before={str(p.relative_to(ROOT)):digest(p) for p in sorted(protected)}
    save(out/'input_hashes_before.json',before)
    params={'old_batch':str(OLD),'baseline_source':'复用旧批次真实main完整displacement，与旧per_frame逐行相等，校验旧summary baseline_sha256；不重跑main','template':'首帧origin亚像素裁片重建float32；与旧固定模板PNG逐像素round一致；保存精确npy和字节hash','methods':METHODS,'quality':{'cc_gt':.85,'translation_norm_lt':7,'rmse_lt':24,'corr_gt':.88,'gradient_condition_lt':30},'baseline_seed':'直接[cx,cy]，不加anchor；continuous false只允许种子诊断，不允许可靠补位','previous':'首帧origin；自身PASS xy-anchor更新；自身FAIL下一帧box重捕获，单列模式；不借其他方法PASS','ncc':'以当帧检测框中心round取71x71 ROI，25x25 TM_CCOEFF_NORMED，峰值模板中心后ECC，计时含粗匹配','cascade':'box PASS原样保留；FAIL同帧NCC ECC；再FAIL才评估条件baseline，fixed offset=anchor-origin，无局部配对偏置；门见逐帧fallback_event','fallback_gates':'continuous、finite、same raw id、box inside、模板外观、X几何距映射点<1.5px、上一连续cascade加baseline增量的切换残差<1.5px；拒绝时NaN不硬接平','dy':'所有方法共用旧几何anchor首参考，单位px，不独立首PASS归零','synthetic':'12段x4目标x10已知小平移x3种横向种子扰动=1440次；相对各自零平移输出测误差，不是实拍真值','timing':'每次perf_counter计时；cascade按实际触发层实测加和估计，非整个重复实验耗时；不含解码绘制编码和main前端成本'}
    save(out/'parameters.json',params)
    results=[]; fig,axs=plt.subplots(12,4,figsize=(26,33),constrained_layout=True)
    started=time.perf_counter()
    for i,v in enumerate(videos):
        result,curves=process(v,out); results.append(result)
        for j,pid in enumerate(['M1','M2','M3','M4']): plot_target(axs[i,j],curves[pid],pid,v['video'])
        save(out/'progress.json',{'completed_videos':len(results),'videos':results})
        print('COMPLETED',v['video'],flush=True)
    axs[0,0].legend(fontsize=6,ncol=3); fig.suptitle('12段×4目标：全帧dy / px；NaN断线；底部各色rug=拒绝；无实拍真值')
    fig.savefig(out/'overview_12x4.png',dpi=130); plt.close(fig)
    aggregate={}
    for name in METHODS:
        mm=[v['metrics'][pid][name] for v in results for pid in ['M1','M2','M3','M4']]
        aggregate[name]={key:sum(m[key] for m in mm) for key in ['frames','pass','recovered_old_fail','lost_old_pass','healthy_xy_gt_0_1px','healthy_xy_gt_0_5px','healthy_xy_gt_1px','total_ms']}
        aggregate[name]['pass_ratio']=aggregate[name]['pass']/aggregate[name]['frames']
        aggregate[name]['mean_ms_per_target']=aggregate[name]['total_ms']/aggregate[name]['frames']
        aggregate[name]['healthy_xy_max_px']=max(m['healthy_xy_difference_px'].get('max',0) for m in mm)
    stages=Counter()
    for v in results:
        for pid in ['M1','M2','M3','M4']: stages.update(v['metrics'][pid]['cascade_stages'])
    after={str(p.relative_to(ROOT)):digest(p) for p in sorted(protected)}
    changed=[k for k in before if before[k]!=after[k]]
    save(out/'hash_verification.json',{'count':len(before),'unchanged':not changed,'changed':changed,'before':before,'after':after})
    reproduction={'mask_mismatches':sum(v['metrics'][p]['box_reproduction']['mask_mismatches'] for v in results for p in ['M1','M2','M3','M4']),'max_xy_abs_error_px':max(v['metrics'][p]['box_reproduction']['max_xy_abs_error_px'] for v in results for p in ['M1','M2','M3','M4'])}
    summary={'videos':results,'aggregate':aggregate,'cascade_stages':dict(stages),'box_reproduction':reproduction,'source_frames':sum(v['source_decoded_frames'] for v in results),'target_frames':sum(v['target_frames'] for v in results),'protected_files':len(before),'inputs_unchanged':not changed,'wall_seconds':time.perf_counter()-started,'output':str(out),'synthetic_registration_runs':sum(v['synthetic_cases'] for v in results)}
    assert summary['source_frames']==20400 and summary['target_frames']==81600 and not changed
    save(out/'summary.json',summary)
    table='|方法|PASS/81600|恢复旧FAIL|损失旧PASS|均值ms/目标|健康帧坐标差最大px|\n|---|---:|---:|---:|---:|---:|\n'
    for name,a in aggregate.items(): table+=f'|{name}|{a["pass"]}|{a["recovered_old_fail"]}|{a["lost_old_pass"]}|{a["mean_ms_per_target"]:.4f}|{a["healthy_xy_max_px"]:.6f}|\n'
    fallback_count=stages.get('baseline_fallback',0)
    limits='baseline末级未被真实场景触发验证，不能宣称整条链已验证。' if not fallback_count else 'baseline末级实际触发；逐帧事件包含连续性门、几何门和切换门，不等于实拍精度验证。'
    text='# 全12段ECC初值与分级重试验证\n\n'
    text+=f'实际全读20400源帧，81600目标帧，四组初值各全量运行；12个H264输出保留分辨率帧率并逐帧全解码。保护{len(before)}个输入/配置/旧关键文件，前后SHA256不变。\n\n'+table
    text+=f'\n原box复现：{json.dumps(reproduction,ensure_ascii=False)}。\n\n级联阶段：{json.dumps(dict(stages),ensure_ascii=False)}。{limits}\n\n'
    text+='## 推荐与边界\n\n优先评估box→NCC+ECC按失败重试，而不是所有帧付出NCC成本：正常box结果原样保留，健康帧不替换；覆盖、损失和速度以表内实测为准。previous使用独立自身PASS，失锁后的box重捕获已单列；baseline seed即使非连续仍可诊断，但不代表其可靠。无人工真值，PASS率是质量门通过率，不是准确率，不能据此做精度冠军排名。\n\n所有dy统一原几何anchor首参考，FAIL用NaN断开，图底rug标拒绝；不平滑、不删尖刺、不拼相对各自首测量的曲线。fallback采用固定几何offset，无局部偏置校正，仍可能有系统几何偏差；严格门可能拒绝真实快速运动。\n\n计时为目标注册核实测，含NCC搜索，级联按真正触发层加和估计，不含检测主线、解码、绘制编码；不把四方法重复实验总耗时当实时性能。\n\n## 合成相对位移试验\n\n48个源参考x10已知小平移=480个图像案例，横向种子扰动0/1.5/3px各运行，共1440次。每段synthetic_translation.json保留误差与原结果，validation.json给分组统计；只比较合成平移相对误差，不是真实拍摄中心真值。\n\n## 文件\n\nindex.html为浅色完整总览；overview_12x4.png为全段失败标记图；每段按视频stem命名，含dy_all_methods.png、per_frame_results.jsonl、metrics.json、video_validation.json、精确模板及来源manifest、baseline_vs_cascade_h264.mp4。parameters.json给出完整参数和口径，hash_verification.json给出输入前后hash。\n'
    (out/'report.md').write_text(text,encoding='utf-8')
    sections=[]
    for v in results:
        f=html.escape(v['folder']); sections.append(f'<section><h2>{html.escape(v["video"])}</h2><p><a href="{f}/metrics.json">全部目标指标/拒绝区间</a> · <a href="{f}/per_frame_results.jsonl">全帧坐标/门</a> · <a href="{f}/validation.json">合成试验汇总</a> · <a href="{f}/video_validation.json">全解码验证</a></p><a href="{f}/dy_all_methods.png"><img loading="lazy" src="{f}/dy_all_methods.png"></a><video controls preload="none" src="{f}/baseline_vs_cascade_h264.mp4"></video></section>')
    content='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>全12段ECC初值验证</title><style>body{background:#f5f7fa;color:#243248;font-family:"Microsoft YaHei",sans-serif;margin:25px auto;padding:20px;max-width:1400px}section,header{background:white;border:1px solid #dbe3ec;border-radius:10px;padding:20px;margin:20px 0}img,video{width:100%}a{color:#1764b0}pre{white-space:pre-wrap}</style><header><h1>全12段ECC初值与级联验证</h1><p>20400源帧 / 81600目标帧；相同固定模板、相同门限；FAIL断线与rug；质量PASS不等于准确率。绿色+为baseline，红色×仅画有效cascade，NCC重试单独文本状态。</p><p>'+html.escape(limits)+'</p><p><a href="report.md">完整报告</a> · <a href="summary.json">全量汇总</a> · <a href="parameters.json">参数与来源</a> · <a href="hash_verification.json">输入保护</a></p><pre>'+html.escape(table)+'</pre></header><a href="overview_12x4.png"><img src="overview_12x4.png"></a>'+''.join(sections)+'</html>'
    (out/'index.html').write_text(content,encoding='utf-8')
    print(json.dumps(E.clean({k:v for k,v in summary.items() if k!='videos'}),ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__': main()
