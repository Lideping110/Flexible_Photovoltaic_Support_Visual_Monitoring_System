# -*- coding: utf-8 -*-
"""仅写新实验目录，逐段调用未修改的生产main并离线比较固定模板ECC。"""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ.pop('PYTHONPATH', None)
import sys
sys.dont_write_bytecode = True
import json
import hashlib
import subprocess
import time
import copy
import importlib.util
import traceback
import html
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.video_split_tmp/batch_ecc_dependencies'))
spec = importlib.util.spec_from_file_location('ecc_experiment', ROOT / '.video_split_tmp/localization_comparison_1203_experiment.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
cv2.setNumThreads(1)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
ENV = os.environ.copy()
ENV.pop('PYTHONPATH', None)
ENV['PYTHONDONTWRITEBYTECODE'] = '1'
PYTHON = ROOT / '.venv/Scripts/python.exe'


def save(p, obj):
    p.write_text(json.dumps(E.clean(obj), ensure_ascii=False, indent=2), encoding='utf-8')


def digest(p):
    if not p.is_file(): return 'MISSING'
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()


def protected_paths(videos):
    names = subprocess.check_output(['git','ls-files','-z'], cwd=ROOT).decode('utf-8').split('\0')
    paths = {ROOT / n for n in names if n and Path(n).suffix.lower() in {'.py','.yaml','.yml','.toml','.lock','.html','.js','.json'}}
    paths.update(videos)
    for folder in ['output/marker', 'output/vibration']:
        paths.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix.lower() not in {'.mp4','.avi','.mov'})
    paths.add(ROOT/'output/events.jsonl')
    for folder in ['output/localization_comparison_1203','output/localization_comparison_1203_pilot']:
        paths.update((ROOT/folder).glob('*.json'))
    paths.add(ROOT/'.video_split_tmp/localization_comparison_1203_experiment.py')
    paths.add(Path(__file__))
    return sorted(paths)


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def decode(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise RuntimeError(f'无法打开视频 {path}')
    data = {'fps':cap.get(cv2.CAP_PROP_FPS), 'width':int(cap.get(3)), 'height':int(cap.get(4)), 'metadata_frames':int(cap.get(7))}
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if frame.shape[:2] != (data['height'],data['width']): raise RuntimeError('视频帧尺寸变化')
        count += 1
    cap.release()
    data['decoded_frames'] = count
    if count == 0: raise RuntimeError('空视频')
    return data


def number(v):
    return v is not None and np.isfinite(v)


def usable(b):
    return b and number(b.get('cx')) and number(b.get('cy')) and b.get('box') is not None


def build_references(video, groups, out):
    # 每目标首个可用测量帧及相对+20/+40/+60/+100的首个可用帧；不借用其他片段模板。
    selections = {}
    for pid, rr in groups.items():
        valid = [r for r in rr if usable(r)]
        if not valid: selections[pid] = []; continue
        first = valid[0]['frame_id']; ids = []
        for offset in [0,20,40,60,100]:
            row = next((r for r in valid if r['frame_id'] >= first+offset and r['frame_id'] not in ids), None)
            if row: ids.append(row['frame_id'])
        selections[pid] = ids
    needed = {f for ids in selections.values() for f in ids}
    frames = {}; cap = cv2.VideoCapture(str(video)); f = 0
    while needed:
        ok, img = cap.read()
        if not ok: break
        if f in needed:
            frames[f] = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); needed.remove(f)
        f += 1
    cap.release()
    refs = {}; audit = {}
    for pid, ids in selections.items():
        if not ids or len(ids) != 5 or any(f not in frames for f in ids):
            audit[pid] = {'ok':False,'reason':'不足5个可用参考帧','frames':ids}; continue
        lookup = {r['frame_id']:r for r in groups[pid]}
        first = lookup[ids[0]]; origin = np.array([first['cx'],first['cy']]); box = np.asarray(first['box'])
        ref = {'template':E.patch(frames[ids[0]],origin,12).astype(np.float32)/255,'radius':12,'anchor':np.zeros(2)}
        box_offset = origin-(box[:2]+box[2:])/2
        fits = []
        for fid in ids:
            b = lookup[fid]; bb = np.asarray(b['box']); seed = (bb[:2]+bb[2:])/2+box_offset; g = frames[fid]
            reg = E.ecc(g,seed,ref); translation = reg['xy']-origin
            starts = [E.xfit(g,seed,6,init=[0,0,a,a+np.pi/2,1.2,0.5,0.4,0,0],nfev=60) for a in [0,np.pi/4]]
            initial = min(starts,key=lambda v:v['gray_rmse'])
            for radius in [3,4,5]:
                fit = E.xfit(g,seed,radius,initial['parameters'],nfev=60)
                fits.append({'frame_id':fid,'radius':radius,'fit':fit,'ecc':reg,'reference_xy':fit['xy']-translation})
        good = [v['reference_xy'] for v in fits if v['fit']['ok'] and v['ecc']['ok']]
        audit[pid] = {'ok':bool(good),'frames':ids,'origin':origin,'box_offset':box_offset,'valid_fits':len(good),'fits':fits,'fallback_to_baseline':False}
        if not good:
            audit[pid]['reason'] = '无合法几何锚点，不回退baseline'; continue
        anchor = np.median(good,axis=0)
        ref.update(anchor=anchor-origin, box_offset=box_offset, first_frame=ids[0])
        audit[pid].update(anchor=anchor,offset=ref['anchor'],spread=E.stats([np.linalg.norm(v-anchor) for v in good]))
        refs[pid] = ref
        cv2.imwrite(str(out/f'{pid}_fixed_reference.png'),np.round(ref['template']*255).astype(np.uint8))
    save(out/'reference_anchor_audit.json',audit)
    return refs


def process(video, out, source):
    basepath = out/'main_output/marker/marker_cam_01/displacement.jsonl'
    rows = [json.loads(line) for line in basepath.open(encoding='utf-8') if line.strip()]
    if not rows: raise RuntimeError('本次main无位移记录')
    groups = {}
    for b in rows: groups.setdefault(b['pid'],[]).append(b)
    for rr in groups.values(): rr.sort(key=lambda b:b['frame_id'])
    pids = sorted(groups); lookup = {(b['frame_id'],b['pid']):b for b in rows}
    if len(lookup) != len(rows): raise RuntimeError('baseline帧/目标重复')
    if any(b['frame_id'] < 0 or b['frame_id'] >= source['decoded_frames'] for b in rows): raise RuntimeError('baseline帧号越界')
    refs = build_references(video,groups,out)
    fps=source['fps']; n=source['decoded_frames']; w=source['width']; h=source['height']
    # 直接向ffmpeg输送原分辨率逐帧BGR，避免中间有损视频。
    command=['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'baseline_vs_candidate_h264.mp4')]
    save(out/'encoding_command.json',command)
    cap=cv2.VideoCapture(str(video)); records={pid:[] for pid in pids}; first_base={}; first_ecc={}; decoded=0
    with (out/'encoder.log').open('w',encoding='utf-8') as log, (out/'per_frame_results.jsonl').open('w',encoding='utf-8') as stream:
        encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=log,stdout=subprocess.DEVNULL,cwd=ROOT,env=ENV)
        try:
            while True:
                ok,img=cap.read()
                if not ok: break
                fid=decoded; decoded+=1; gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); original=img.copy(); tiles=[]
                boxes=[lookup[(fid,p)]['box'] for p in pids if (fid,p) in lookup]
                for pid in pids:
                    b=lookup.get((fid,pid)); ref=refs.get(pid)
                    rec={'frame_id':fid,'time_s':fid/fps,'pid':pid,'baseline_raw':b,'baseline_dy_mm':None,'ecc_dy_mm':None,'ecc':{'ok':False,'reason':'目标缺失' if b is None else '参考模板或几何锚点不可用'}}
                    if b and number(b.get('cum_dy_mm')):
                        first_base.setdefault(pid,b['cum_dy_mm']); rec['baseline_dy_mm']=b['cum_dy_mm']-first_base[pid]
                    if b and ref and fid>=ref['first_frame']:
                        bb=np.asarray(b['box']); seed=(bb[:2]+bb[2:])/2+ref['box_offset']; er=E.ecc(gray,seed,ref)
                        try: er.update(E.appearance(gray,er['xy'],ref))
                        except (ValueError,cv2.error,np.linalg.LinAlgError) as exc: er.update(ok=False,reason=str(exc))
                        passed=bool(er['ok'] and er.get('template_rmse',float('inf'))<24 and er.get('template_correlation',-1)>0.88 and er.get('gradient_condition',float('inf'))<30)
                        er['ok']=passed; er['reason']='PASS' if passed else 'FAIL：配准或光度/梯度质量门未通过'; rec.update(ecc=er,box_seed=seed)
                        if passed and number(b.get('mm_per_px')):
                            first_ecc.setdefault(pid,float(er['xy'][1])); rec['ecc_dy_mm']=(float(er['xy'][1])-first_ecc[pid])*b['mm_per_px']
                    if usable(b):
                        cv2.drawMarker(img,tuple(np.round([b['cx'],b['cy']]).astype(int)),(0,180,0),cv2.MARKER_CROSS,17,1,cv2.LINE_AA)
                    er=rec['ecc']; point=er.get('xy')
                    if point is not None:
                        cv2.drawMarker(img,tuple(np.round(point).astype(int)),(0,0,255),cv2.MARKER_TILTED_CROSS,13,1,cv2.LINE_AA)
                    if b:
                        bb=np.asarray(b['box']); cx,cy=np.round((bb[:2]+bb[2:])/2).astype(int)
                        E.put(img,f'{pid} ECC {"PASS" if er['ok'] else "FAIL"}',(max(2,cx-45),max(55,cy-25)),(0,0,255),.42)
                        if len(tiles)<6:
                            center=np.array([cx,cy]); raw=cv2.getRectSubPix(original,(41,41),(float(cx),float(cy))); tile=cv2.resize(raw,(164,164),interpolation=cv2.INTER_NEAREST)
                            if usable(b): cv2.drawMarker(tile,tuple(np.round((np.array([b['cx'],b['cy']])-center+20)*4+1.5).astype(int)),(0,180,0),cv2.MARKER_CROSS,19,1,cv2.LINE_AA)
                            if point is not None: cv2.drawMarker(tile,tuple(np.round((point-center+20)*4+1.5).astype(int)),(0,0,255),cv2.MARKER_TILTED_CROSS,17,1,cv2.LINE_AA)
                            E.put(tile,f'{pid} {"PASS" if er['ok'] else "FAIL"}',(3,16),(0,0,255),.4); tiles.append(tile)
                    stream.write(json.dumps(E.clean(rec),ensure_ascii=False)+'\n'); records[pid].append(rec)
                # 放大图只放在与所有目标框均不相交的底部，无法安全放置则不叠加。
                if tiles:
                    length=164*len(tiles)
                    if length<=w and not any(b[3]>=h-164 and b[0]<length for b in boxes): img[h-164:h,:length]=np.hstack(tiles)
                E.put(img,f'f{fid}/{n-1} t={fid/fps:.2f}s | baseline GREEN + | ECC RED x | NO GROUND TRUTH',(10,25),scale=.55)
                encoder.stdin.write(img.tobytes())
                if fid%600==0: print(f'ECC {video.name} {fid}/{n}',flush=True)
        finally:
            cap.release(); encoder.stdin.close(); code=encoder.wait()
    if code or decoded!=n: raise RuntimeError(f'编码/输入解码不完整 {code} {decoded}/{n}')
    fig,axes=plt.subplots(len(pids),1,figsize=(15,max(4,3*len(pids))),squeeze=False,constrained_layout=True)
    metrics={}
    for ax,pid in zip(axes[:,0],pids):
        rr=records[pid]; t=np.arange(n)/fps; a=np.array([np.nan if r['baseline_dy_mm'] is None else r['baseline_dy_mm'] for r in rr]); c=np.array([np.nan if r['ecc_dy_mm'] is None else r['ecc_dy_mm'] for r in rr]); diff=c-a; paired=np.isfinite(diff); fail=np.array([not r['ecc']['ok'] for r in rr]); missing=sum(r['baseline_raw'] is None for r in rr)
        ax.plot(t,a,color='#149447',lw=.8,label='当前完整主链 baseline'); ax.plot(t,c,color='#e02b2b',lw=.8,label='固定模板平移 ECC'); ax.plot(t[fail],np.full(int(fail.sum()),.025),'|',color='#e02b2b',transform=ax.get_xaxis_transform(),label='ECC失败/缺失')
        ax.set_title(f'{pid} · dy'); ax.set_ylabel('相对各自首测量 / mm'); ax.set_xlabel('源视频时间 / s'); ax.grid(alpha=.2); ax.legend(fontsize=8)
        metrics[pid]={'frames':n,'baseline_missing':missing,'baseline_noncontinuous':sum(r['baseline_raw'] is not None and not r['baseline_raw'].get('continuous') for r in rr),'ecc_pass':int((~fail).sum()),'ecc_fail_including_missing':int(fail.sum()),'paired_valid':int(paired.sum()),'dy_difference_rms_mm':float(np.sqrt(np.mean(diff[paired]**2))) if paired.any() else None,'dy_difference_abs_max_mm':float(np.max(abs(diff[paired]))) if paired.any() else None,'mm_per_px_values':sorted({r['baseline_raw']['mm_per_px'] for r in rr if r['baseline_raw'] and number(r['baseline_raw'].get('mm_per_px'))})}
    fig.suptitle(f'{video.name}：全程竖向位移\n绿线baseline / 红线ECC；原始数据、不平滑、不删尖刺；失败断开；无真值，不代表精度排名',fontsize=12)
    fig.savefig(out/'dy_displacement_comparison_full.png',dpi=150); plt.close(fig)
    validation=decode(out/'baseline_vs_candidate_h264.mp4')
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames','-of','json',str(out/'baseline_vs_candidate_h264.mp4')],env=ENV))
    encoded=(out/'baseline_vs_candidate_h264.mp4').read_bytes(); faststart=encoded.find(b'moov')<encoded.find(b'mdat'); del encoded
    validation.update(ffprobe=probe,faststart=faststart,frame_count_matches=validation['decoded_frames']==n,source=source)
    assert validation['frame_count_matches'] and validation['width']==w and validation['height']==h and abs(validation['fps']-fps)<1e-4 and probe['streams'][0]['codec_name']=='h264' and probe['streams'][0]['pix_fmt']=='yuv420p' and faststart
    main_video=out/'main_output/marker/marker_cam_01/marker_cam_01_annotated.mp4'
    validation['main_annotated']=decode(main_video); assert validation['main_annotated']['decoded_frames']==n
    save(out/'video_validation.json',validation)
    result={'video':video.name,'status':'ok','source':source,'baseline_rows':len(rows),'baseline_sha256':digest(basepath),'baseline_unique_frames':len({b['frame_id'] for b in rows}),'targets':metrics,'ecc_fail_count':sum(v['ecc_fail_including_missing'] for v in metrics.values()),'validation':validation}
    save(out/'metrics.json',result)
    return result


def report(out, summary):
    sections=[]
    for v in summary['videos']:
        folder=v['folder']; title=html.escape(v['video']); detail=html.escape(json.dumps(v.get('targets',v.get('error')),ensure_ascii=False,indent=2))
        sections.append(f'<section><h2>{title} · {v["status"]}</h2><p><a href="{folder}/metrics.json">指标</a> · <a href="{folder}/per_frame_results.jsonl">原始逐帧记录</a> · <a href="{folder}/main.log">真实main日志</a> · <a href="{folder}/video_validation.json">视频验证</a></p><a href="{folder}/dy_displacement_comparison_full.png"><img loading="lazy" src="{folder}/dy_displacement_comparison_full.png"></a><video controls preload="none" src="{folder}/baseline_vs_candidate_h264.mp4"></video><details><summary>逐目标统计</summary><pre>{detail}</pre></details></section>')
    text='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>全部视频：真实主链与固定模板ECC</title><style>body{font-family:"Microsoft YaHei",sans-serif;background:#f5f7fa;color:#253249;max-width:1250px;margin:30px auto;padding:0 22px}section,.note{background:white;border:1px solid #dbe2ea;border-radius:12px;padding:20px;margin:22px 0}a{color:#1764b0}img,video{width:100%;margin:12px 0}pre{white-space:pre-wrap}h1{font-size:28px}</style><h1>全部视频：当前完整主链 baseline vs 固定模板平移 ECC</h1><div class="note"><p>每段均实际运行 main.py --config 独立配置 --refresh-init --no-dashboard。只改变输入、输出和无关相机开关，不修改生产代码或根配置。所有main产物独立隔离。</p><p>绿线/绿色＋为主链；红线/红色×为ECC。dy分别相对各自首测量归零，共用每目标main真实mm_per_px。不平滑、不插值、不删尖刺，失败断线并保留原始记录。</p><p>ECC每帧仅用真实检测框加固定参考框偏置初始化，不用当帧baseline定位；每段每目标独立固定模板，5帧多尺度X模型建立参考锚点，无合法锚点即FAIL，不回退baseline。</p><p><strong>无人工真值：方法差异RMS不是精度误差；平滑度、模板残差不能证明几何精度。锚点模型可能有系统偏差，旋转、缩放、模糊、形变也会影响ECC。</strong></p><p><a href="summary.json">聚合summary</a> · <a href="hash_verification.json">前后哈希核验</a> · <a href="parameters.json">方法参数与隔离审计</a></p></div>'+''.join(sections)+'</html>'
    (out/'index.html').write_text(text,encoding='utf-8')


def main():
    out=ROOT/'output'/('batch_baseline_ecc_'+datetime.now().strftime('%Y%m%d_%H%M%S')); out.mkdir(exist_ok=False)
    print('OUTPUT',out,flush=True)
    videos=sorted((ROOT/'babiao/1202').glob('*.mp4')); assert len(videos)==12,len(videos)
    paths=protected_paths(videos); before=hashes(paths); save(out/'input_hashes_before.json',before)
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))
    production={k:v for k,v in before.items() if k.endswith(('.py','.yaml','.yml','.toml','.lock')) and not k.startswith('output/')}
    save(out/'parameters.json',{'python':str(PYTHON),'environment':{'PYTHONPATH':'已移除','PYTHONDONTWRITEBYTECODE':'1'},'source_script':str(Path(__file__)),'reused_experiment_sha256':digest(E.Path(E.__file__)),'baseline':'实际执行当前生产main完整主链，直接读取本轮displacement.jsonl的cum_dy_mm；不重写baseline','allowed_config_changes':['目标相机url','runtime.output_dir','无关camera enabled=false'],'output_audit':{'utils/config.py':'runtime.output_dir绝对路径传递','utils/supervisor.py':'清理、事件、振动和导出均依output_dir','utils/recorder.py':'所有JSONL与完成标记依output_dir','utils/persist.py':'init_paths依output_dir','marker_subpixel_tracker/spectrum.py':'运行时明确传入隔离output_dir','viz/clip_retention.py':'配置output_dir/vibration；URL字符串不构成实际写路径'},'ecc':{'implementation':'复用ecc/appearance/xfit；MOTION_TRANSLATION','radius':12,'iterations':45,'epsilon':1e-5,'gauss_filter':3,'cc_min':.85,'translation_norm_max':7,'template_rmse_max':24,'correlation_min':.88,'gradient_condition_max':30,'anchor_frames':'首个可用帧及相对+20,+40,+60,+100的首个可用帧，必须5帧','anchor_radii':[3,4,5],'initialization':'当帧main真实检测框中心+参考帧baseline定位相对参考框中心偏置；不用当帧baseline定位','anchor_failure':'FAIL，无baseline回退'},'production_hashes':production})
    summary={'created_at':datetime.now().astimezone().isoformat(),'output':str(out),'videos':[]}
    for index,video in enumerate(videos,1):
        folder=f'{index:02d}'; target=out/folder; target.mkdir()
        print(f'BEGIN {index}/12 {video.name}',flush=True)
        item={'video':video.name,'folder':folder,'status':'failed'}
        try:
            current=hashes([ROOT/k for k in production]); assert current==production,'生产源码/配置发生外部变化，停止执行'
            source=decode(video); save(target/'source_validation.json',source)
            config=copy.deepcopy(cfg)
            for cam in config['cameras']:
                if cam['id']=='marker_cam_01': cam['url']=str(video.resolve())
                else: cam['enabled']=False
            config['runtime']['output_dir']=str((target/'main_output').resolve())
            configpath=target/'config.yaml'; configpath.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
            normalized=copy.deepcopy(config); normalized['runtime']['output_dir']=cfg['runtime']['output_dir']
            for cam,original in zip(normalized['cameras'],cfg['cameras']):
                if cam['id']=='marker_cam_01': cam['url']=original['url']
                else:
                    if 'enabled' in original: cam['enabled']=original['enabled']
                    else: cam.pop('enabled',None)
            assert normalized==cfg,'独立配置存在未授权参数差异'
            cmd=[str(PYTHON),str(ROOT/'main.py'),'--config',str(configpath),'--refresh-init','--no-dashboard']
            save(target/'run_provenance.json',{'command':cmd,'cwd':str(ROOT),'environment':{'PYTHONPATH':None,'PYTHONDONTWRITEBYTECODE':'1'},'config_sha256':digest(configpath),'production_hashes':production,'baseline_reused':False,'config_other_parameters_identical':True,'started_at':datetime.now().astimezone().isoformat()})
            with (target/'main.log').open('w',encoding='utf-8') as log:
                code=subprocess.run(cmd,cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT).returncode
            save(target/'main_exit.json',{'exit_code':code,'finished_at':datetime.now().astimezone().isoformat()})
            if code: raise RuntimeError(f'main退出码 {code}')
            assert (target/'main_output/marker/marker_cam_01/.rec_done').is_file(),'缺少完整主链完成标记'
            item.update(process(video,target,source))
        except Exception as exc:
            item.update(error=str(exc),traceback=traceback.format_exc()); save(target/'failure.json',item); print('FAILED',video.name,repr(exc),flush=True)
        summary['videos'].append(item); save(out/'summary.json',summary); report(out,summary)
        print('DONE',index,item['status'],flush=True)
        if '生产源码/配置发生外部变化' in item.get('error',''): break
    after=hashes(paths); save(out/'input_hashes_after.json',after)
    changed={k:{'before':v,'after':after.get(k)} for k,v in before.items() if v!=after.get(k)}
    verification={'unchanged':not changed,'protected_count':len(before),'changed':changed,'scope':'生产源码/配置、当前marker非视频产物、振动侧车、旧对比关键JSON、全部12个源视频；不重复哈希巨大旧视频'}
    save(out/'hash_verification.json',verification)
    summary.update(success_count=sum(v['status']=='ok' for v in summary['videos']),failure_count=sum(v['status']!='ok' for v in summary['videos']),hash_verification=verification,finished_at=datetime.now().astimezone().isoformat())
    save(out/'summary.json',summary); report(out,summary)
    print('FINAL',json.dumps(E.clean(summary),ensure_ascii=False),flush=True)


if __name__=='__main__': main()
