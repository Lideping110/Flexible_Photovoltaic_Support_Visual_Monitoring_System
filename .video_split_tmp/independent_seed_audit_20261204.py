# -*- coding: utf-8 -*-
"""独立逐记录验收；只写独立验收结果，不运行生产入口。"""
import json, hashlib, struct, subprocess, sys
from pathlib import Path
from collections import Counter
import importlib.util
import cv2
import numpy as np
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'output/ecc_seed_validation_20261204_081148'
OLD = ROOT/'output/batch_baseline_ecc_20261203_185123'
load = lambda p: json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def bits(x): return struct.pack('!d',float(x))
def exact(a,b): return len(a)==len(b) and all(bits(x)==bits(y) for x,y in zip(a,b))
errors=[]
def check(ok,msg):
    if not ok: errors.append(msg)
methods=['original','box','baseline','previous','ncc','cascade']
report={'status':'RUNNING','scope':'全12段逐记录与旧记录、原baseline交叉复算；不重跑main，不修改原报告。','videos':[], 'baseline_lost_events':[], 'remaining_failures':{},'fallback_events':[]}
summary=load(OUT/'summary.json'); totals={m:Counter() for m in methods}; stages=Counter(); modes=Counter(); failures={m:[] for m in methods}; protected_output={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file()}
for v in summary['videos']:
    folder=v['folder']; n=v['source_decoded_frames']; dst=OUT/folder; old=OLD/folder
    originals={(r['frame_id'],r['pid']):r for r in rows(old/'per_frame_results.jsonl')}
    bases={(r['frame_id'],r['pid']):r for r in rows(old/'main_output/marker/marker_cam_01/displacement.jsonl')}
    refs=load(dst/'reference_manifest.json'); counts={p:{m:Counter() for m in methods} for p in refs}; state={p:refs[p]['origin'] for p in refs}; lost={p:False for p in refs}; seen=set(); inv=Counter()
    for r in rows(dst/'per_frame_results.jsonl'):
        fid,pid=r['frame_id'],r['pid']; key=(fid,pid); label=f'{folder}/{pid}/{fid}'; seen.add(key); rs=r['results']; original=originals[key]['ecc']; b=r['baseline_raw']
        check(rs['original']==original,label+' 原始结果不一致'); check(b==bases[key],label+' baseline来源不一致')
        for m in methods:
            e=rs[m]; c=counts[pid][m]; c.update(frames=1,pass_count=int(e['ok']),recovered_old_fail=int(e['ok'] and not original['ok']),lost_old_pass=int(original['ok'] and not e['ok']))
            if not e['ok']: failures[m].append([v['video'],pid,fid])
            if e['ok']: check(all(np.isfinite(e['xy'])),label+' 非有限PASS')
        check(rs['box']['ok']==original['ok'],label+' box状态改变')
        check(exact(rs['box']['xy'],original['xy']),label+' box坐标位不一致')
        if original['ok']:
            inv['old_pass_checked']+=1
            for field,value in original.items():
                if field=='reason': continue
                check(rs['cascade'].get(field)==value,label+' 级联旧PASS字段不同 '+field)
            check(exact(rs['cascade']['xy'],original['xy']),label+' 级联旧PASS坐标位不同')
            check(rs['cascade']['stage']=='box',label+' 旧PASS级联阶段异常')
        e=rs['previous']; mode='box_reacquire' if lost[pid] else ('origin' if fid==0 else 'self_previous_pass'); seed=originals[key]['box_seed'] if lost[pid] else state[pid]
        check(e['seed_mode']==mode,label+' previous来源异常'); check(exact(e['seed'],seed),label+' previous递推异常'); modes[mode]+=1
        if e['ok']: state[pid]=(np.asarray(e['xy'])-np.asarray(refs[pid]['anchor_offset'])).tolist()
        lost[pid]=not e['ok']
        stage='box' if rs['box']['ok'] else ('ncc_retry' if rs['ncc']['ok'] else ('baseline_fallback' if r['fallback_event']['ok'] else 'FAIL'))
        check(rs['cascade']['stage']==stage,label+' 级联选择异常'); stages[stage]+=1
        if original['ok'] and not rs['baseline']['ok']:
            report['baseline_lost_events'].append({'video':v['video'],'pid':pid,'frame_id':fid,'continuous':b['continuous'],'raw_track_id':b['raw_track_id'],'baseline_seed':rs['baseline']['seed'],'baseline_result':rs['baseline'],'original':original})
        if r['fallback_event'] is not None:
            event={'video':v['video'],'pid':pid,'frame_id':fid,'failed_fallback_gates':[k for k,val in r['fallback_event']['gates'].items() if not val],'fallback':r['fallback_event'],'methods':rs,'baseline_raw':b}
            report['fallback_events'].append(event)
    expected={(f,p) for f in range(n) for p in refs}; check(seen==expected and len(originals)==n*4,folder+' 记录覆盖异常')
    for p,mm in counts.items():
        for m,c in mm.items():
            totals[m].update(c)
            for key,value in [('frames',c['frames']),('pass',c['pass_count']),('recovered_old_fail',c['recovered_old_fail']),('lost_old_pass',c['lost_old_pass'])]: check(v['metrics'][p][m][key]==value,f'{folder}/{p}/{m}/{key} 汇总不符')
    media=dst/'baseline_vs_cascade_h264.mp4'; probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(media)],encoding='utf-8')); stream=next(s for s in probe['streams'] if s['codec_type']=='video'); declared=load(dst/'video_validation.json')
    check(int(stream['nb_frames'])==n and stream['codec_name']=='h264' and stream['width']==declared['width'] and stream['height']==declared['height'] and abs(float(stream['duration'])-n/declared['fps'])<.051,folder+' 视频探测不符')
    report['videos'].append({'video':v['video'],'rows':len(seen),'old_pass_invariance':dict(inv),'counts':counts,'independent_ffprobe':probe,'existing_full_cv_decode':declared})
    print('已逐记录核验',folder,len(seen),flush=True)
for m,c in totals.items():
    for key,val in [('frames',c['frames']),('pass',c['pass_count']),('recovered_old_fail',c['recovered_old_fail']),('lost_old_pass',c['lost_old_pass'])]: check(summary['aggregate'][m][key]==val,'全局 '+m+'/'+key+' 不符')
report.update(totals=totals,cascade_stages=stages,previous_seed_modes=modes,remaining_failures=failures,ncc_previous_same_remaining=failures['ncc']==failures['previous'])
check(sum(v['rows'] for v in report['videos'])==81600,'总记录不是81600'); check(dict(stages)==summary['cascade_stages'],'级联阶段汇总不符')
lost_events=report['baseline_lost_events']; report['baseline_loss_distribution']={'by_video_pid':dict(Counter(e['video']+'/'+e['pid'] for e in lost_events)),'by_continuous':dict(Counter(str(e['continuous']) for e in lost_events)),'failed_gates':dict(Counter(g for e in lost_events for g in e['baseline_result']['failed_gates']))}
report['pngs']=[]
for p in OUT.rglob('*.png'):
    image=cv2.imdecode(np.fromfile(str(p),dtype=np.uint8),cv2.IMREAD_UNCHANGED); check(image is not None,'PNG解码失败 '+str(p)); report['pngs'].append({'file':str(p.relative_to(OUT)),'shape':list(image.shape) if image is not None else None})
spec=importlib.util.spec_from_file_location('independent_helpers',ROOT/'.video_split_tmp/verify_seed_validation_20261204.py'); helpers=importlib.util.module_from_spec(spec); spec.loader.exec_module(helpers)
try: report['verified_html_links']=helpers.inspect_html(OUT)
except Exception as exc: errors.append('HTML链接 '+str(exc))
manifest=load(OUT/'input_hashes_before.json'); hv=load(OUT/'hash_verification.json'); check(manifest==hv['before']==hv['after'],'哈希前后清单不一致'); changed=[]
for name,digest in manifest.items():
    p=ROOT/name
    if not p.is_file() or sha(p)!=digest: changed.append(name)
report['hash_verification']={'checked_files':len(manifest),'changed':changed,'declared_count':hv['count'],'manifest_before_after_equal':manifest==hv['before']==hv['after']}; check(not changed,'保护文件哈希变化')
report['existing_output_unchanged']=all((OUT/name).is_file() and sha(OUT/name)==digest for name,digest in protected_output.items()); check(report['existing_output_unchanged'],'原产物在核验期间变化')
report['limitations']=['逐位不变专指JSON中保存的双精度坐标及共同旧结果字段，不表示真实几何精度。','独立ffprobe核对全部12视频；原脚本全帧cv解码记录作为交叉证据，不将probe本身冒称完整像素解码。','previous状态来源逐帧数值重放；未重新运行全部ECC。','图像诊断不调整质量门，不将其他门或种子结果冒充原门结果。']
# 只针对残余失败及相邻帧读取原视频，保持原门限和ECC参数。
sys.path.insert(0,str(ROOT/'.video_split_tmp/batch_ecc_dependencies'))
spec=importlib.util.spec_from_file_location('seed_probe',ROOT/'.video_split_tmp/ecc_seed_validation_20261204.py'); probe_module=importlib.util.module_from_spec(spec); spec.loader.exec_module(probe_module)
cv2.setNumThreads(1)
report['residual_image_diagnostics']=[]
for event in report['fallback_events']:
    video,pid,fid=event['video'],event['pid'],event['frame_id']; dest=OUT/Path(video).stem
    manifest=load(dest/'reference_manifest.json')[pid]
    ref={'radius':12,'template':np.load(dest/f'{pid}_template_exact.npy'),'anchor':np.array(manifest['anchor_offset'])}
    cap=cv2.VideoCapture(str(ROOT/'babiao/1202'/video)); neighborhood=[]; probes=[]
    records={r['frame_id']:r for r in rows(dest/'per_frame_results.jsonl') if r['pid']==pid and fid-2<=r['frame_id']<=fid+2}
    for frame_id in range(fid-2,fid+3):
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame_id); ok,image=cap.read(); check(ok,f'残余原帧不可解码 {video}/{frame_id}')
        if not ok: continue
        g=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); record=records[frame_id]
        result=probe_module.run(g,record['results']['box']['seed'],ref)
        neighborhood.append({'frame_id':frame_id,'original_shape':list(image.shape),'gray_frame_sha256':hashlib.sha256(g.tobytes()).hexdigest(),'box_rerun':probe_module.E.clean(result),'recorded_box':record['results']['box']})
        if frame_id==fid:
            base=np.array(record['results']['box']['seed'])
            for dy in [-2,-1,0,1,2]:
                for dx in [-2,-1,0,1,2]:
                    p=probe_module.run(g,base+[dx,dy],ref); probes.append({'delta':[dx,dy],'result':probe_module.E.clean(p)})
    cap.release()
    report['residual_image_diagnostics'].append({'video':video,'pid':pid,'frame_id':fid,'neighbors':neighborhood,'seed_probes':probes,'probe_pass_count':sum(p['result']['ok'] for p in probes),'probe_corr_range':[min(p['result'].get('template_correlation',0) for p in probes),max(p['result'].get('template_correlation',0) for p in probes)],'interpretation':'小范围seed探针沿用原门，结果不替换原帧；外观低相关或种子敏感仅作诊断，不能证明真实中心误差。'})
report['independent_ffmpeg_null']=[]
for v in summary['videos']:
    media=OUT/v['folder']/'baseline_vs_cascade_h264.mp4'
    proc=subprocess.run(['ffmpeg','-hide_banner','-v','error','-xerror','-i',str(media),'-map','0:v:0','-f','null','-'],capture_output=True,text=True)
    check(proc.returncode==0,'独立ffmpeg全解码失败 '+v['video'])
    report['independent_ffmpeg_null'].append({'video':v['video'],'returncode':proc.returncode,'stderr':proc.stderr})
report['limitations'][1]='全部12个输出视频独立ffprobe并以ffmpeg -xerror -f null完整解码；同时核对原全帧cv解码记录。'
report['errors']=errors; report['status']='PASS' if not errors else 'FAIL'
(OUT/'independent_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({k:report[k] for k in ['status','totals','cascade_stages','previous_seed_modes','baseline_loss_distribution','ncc_previous_same_remaining','hash_verification','errors']},ensure_ascii=False,indent=2),flush=True)
