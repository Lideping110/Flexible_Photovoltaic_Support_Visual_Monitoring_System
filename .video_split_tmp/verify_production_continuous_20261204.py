# -*- coding: utf-8 -*-
"""逐源帧验证生产连续定位；只写全新验证目录，不运行 main。"""
import sys
sys.dont_write_bytecode = True
import argparse
import copy
import hashlib
import importlib.util
import json
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'output/batch_baseline_ecc_20261203_185123'
MODULE = ROOT / 'marker_subpixel_tracker/continuous_localization.py'


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def save(path, value):
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def finite(x):
    return x is not None and np.asarray(x).shape == (2,) and np.isfinite(x).all()


def stats(values):
    a = np.asarray(values, dtype=float)
    return {'count': len(a), 'mean': float(a.mean()) if a.size else None,
            'rms': float(np.sqrt(np.mean(a*a))) if a.size else None,
            'abs_max': float(np.max(np.abs(a))) if a.size else None}


def boundaries(mod):
    C = mod.ContinuousLocalizer
    rng = np.random.default_rng(121204)
    g = rng.integers(0, 256, (160, 160), dtype=np.uint8)
    box = [60, 60, 100, 100]; center = [80., 80.]
    checks = []
    def check(name, ok, detail=None):
        checks.append({'name': name, 'passed': bool(ok), 'detail': clean(detail)})
    c = C()
    r = c.resolve('A', g, box, None, False, 0, 1)
    check('首次无baseline不虚构零点', r['center'] is None and not r['measurement_valid'], r)
    r = c.resolve('A', g, box, center, False, 1, 1)
    check('不可靠baseline不建立fixed', c.states['A']['fixed'] is None and not r['measurement_valid'], r)
    r = c.resolve('A', g, box, center, True, 2, 1)
    check('可靠初始化且零anchor', r['source'] == 'baseline_initial' and r['measurement_valid'] and np.array_equal(r['center'], center) and np.array_equal(c.states['A']['fixed']['center'], center), r)
    fixed = copy.deepcopy(c.states['A']['fixed']); short = copy.deepcopy(c.states['A']['short'])
    for fid in (3, 4, 5):
        r = c.hold('A', fid, '测试检测缺失')
        check('连续缺检测hold计数_' + str(fid), r['held_frames'] == fid-2 and not r['measurement_valid'], r)
    check('hold不修改fixed和short', clean(c.states['A']['fixed']) == clean(fixed) and clean(c.states['A']['short']) == clean(short))
    r = c.resolve('A', g, box, center, True, 6, 1)
    check('恢复正常归位', r['measurement_valid'] and r['held_frames'] == 0 and np.linalg.norm(r['center']-center)<.05, r)
    reference = copy.deepcopy(c.states['A']['short'])
    def fake_ecc(gray, seed, ref, source):
        return (np.array(center) if source == 'ecc_short' else None), {'source': source, 'ok': source == 'ecc_short'}
    with patch.object(mod, '_ecc', side_effect=fake_ecc), patch.object(mod, '_ncc', return_value=(None, {'source': 'ecc_ncc', 'ok': False})):
        r = c.resolve('A', g, box, None, False, 7, 1)
    check('short只可退化且不更新可靠模板', r['source']=='ecc_short' and not r['measurement_valid'] and r['quality']=='degraded' and clean(c.states['A']['short'])==clean(reference) and clean(c.states['A']['fixed'])==clean(fixed), r)
    r = c.resolve('A', g, box, center, True, 0, 1)
    check('frame_id重置保留fixed且清short', clean(c.states['A']['fixed'])==clean(fixed) and c.states['A']['short'] is None, r)
    r = c.resolve('A', g, box, center, True, 1, 2)
    check('raw_id变化保留fixed且清short', clean(c.states['A']['fixed'])==clean(fixed) and c.states['A']['short'] is None, r)
    for name, image, bb, xy in [('图像边界', g, [0,0,15,15], [3.,3.]), ('平坦图', np.full_like(g,128), box, center)]:
        q = C(); r = q.resolve('A', image, bb, xy, True, 0, 1)
        check(name+'不可初始化假PASS', not r['measurement_valid'] and q.states['A']['fixed'] is None, r)
    r = c.resolve('A', np.full_like(g,128), box, center, True, 8, 2)
    check('平坦图已有模板不可ECC假PASS', not r['measurement_valid'] and not r['source'].startswith('ecc_'), r)
    off = C({'enabled': False}); r = off.resolve('A', g, box, center, True, 0, 1)
    check('enabled_false兼容', r['source']=='baseline_compatibility' and r['measurement_valid'] and np.array_equal(r['center'],center), r)
    r = off.resolve('A', g, box, None, False, 1, 1)
    check('enabled_false空中心不虚构', r['center'] is None and not r['measurement_valid'], r)
    isolated = C(); mixed = C()
    aa = []; bb = []
    for fid in range(4):
        aa.append(isolated.resolve('A',g,box,center,True,fid,1))
        bb.append(mixed.resolve('A',g,box,center,True,fid,1))
        mixed.resolve('B',g,[100,100,140,140],[120.,120.],True,fid,9)
    check('pid交错状态隔离', clean(aa)==clean(bb))
    other = C(); r = other.hold('A',0)
    check('新实例片段状态隔离', r['center'] is None and other.states['A']['fixed'] is None)
    return {'passed': all(x['passed'] for x in checks), 'checks': checks}


def replay(mod, item, output):
    old = OLD / item['folder']; target = output / item['folder']; target.mkdir()
    baseline = old / 'main_output/marker/marker_cam_01/displacement.jsonl'
    config = yaml.safe_load((old/'config.yaml').read_text(encoding='utf-8'))
    video = Path(next(c['url'] for c in config['cameras'] if c['id']=='marker_cam_01'))
    if not video.is_absolute(): video = ROOT/video
    before = digest(baseline)
    rows = [json.loads(s) for s in baseline.read_text(encoding='utf-8').splitlines() if s.strip()]
    lookup = {(r['frame_id'],r['pid']):r for r in rows}
    assert len(rows)==len(lookup), 'baseline键重复'
    pids = sorted({r['pid'] for r in rows})
    ecc = {}
    with (old/'per_frame_results.jsonl').open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); e=r.get('ecc',{})
            if e.get('ok') and finite(e.get('xy')):
                ecc[r['frame_id'],r['pid']] = {'xy': np.array(e['xy'],dtype=float), 'dy_mm': r.get('ecc_dy_mm')}
    c=mod.ContinuousLocalizer(); cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise RuntimeError('无法打开源视频 '+str(video))
    metrics={p:{'sources':Counter(),'qualities':Counter(),'total':0,'finite':0,'reliable':0,'degraded':0,'held':0,'measurement_valid':0,'frame_1704':None} for p in pids}
    paired={p:[] for p in pids}; origins={}; ecc_origins={}; frames=0; violations=[]
    with (target/'per_frame_results.jsonl').open('x',encoding='utf-8') as stream:
        while True:
            ok,img=cap.read()
            if not ok: break
            fid=frames; frames+=1; gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            for pid in pids:
                b=lookup.get((fid,pid))
                if b is None: r=c.hold(pid,fid,'baseline检测记录缺失')
                else:
                    xy=[b.get('cx'),b.get('cy')]
                    if not finite(xy): xy=None
                    r=c.resolve(pid,gray,b.get('box'),xy,bool(b.get('continuous')),fid,b.get('raw_track_id'))
                m=metrics[pid]; m['total']+=1; m['sources'][r['source']]+=1; m['qualities'][r['quality']]+=1
                m['finite']+=int(finite(r['center'])); m['measurement_valid']+=int(r['measurement_valid'])
                for q in ('reliable','degraded','held'): m[q]+=int(r['quality']==q)
                if r['measurement_valid'] and (r['quality']!='reliable' or not finite(r['center'])): violations.append({'pid':pid,'frame_id':fid,'result':clean(r)})
                if finite(r['center']): origins.setdefault(pid,{'frame_id':fid,'xy':np.array(r['center'])})
                e=ecc.get((fid,pid))
                if e is not None: ecc_origins.setdefault(pid,{'frame_id':fid,'xy':e['xy']})
                rec={'frame_id':fid,'pid':pid,'result':r,'old_ecc_pass':e is not None}
                if fid==1704: m['frame_1704']=clean(rec)
                scale=b.get('mm_per_px') if b else None
                if e is not None and finite(r['center']) and scale is not None:
                    paired[pid].append({'frame_id':fid,'xy':np.array(r['center']), 'old_xy':e['xy'], 'scale':float(scale),'valid':bool(r['measurement_valid']),'old_dy_mm':e['dy_mm']})
                stream.write(json.dumps(clean(rec),ensure_ascii=False,allow_nan=False)+'\n')
            if fid%600==0: print('进度',item['video'],fid,flush=True)
    cap.release()
    for pid,m in metrics.items():
        pairs=paired[pid]; origin=origins.get(pid); old_origin=ecc_origins.get(pid)
        m['first_output']=clean(origin); m['old_first_pass']=clean(old_origin)
        m['fixed_reference']=clean({k:v for k,v in (c.states[pid]['fixed'] or {}).items() if k!='template'})
        for reliable_only,label in [(False,'all_finite_old_pass'),(True,'reliable_old_pass')]:
            pp=[r for r in pairs if not reliable_only or r['valid']]
            # 各自首测量归零保留初始化时刻变化；共时刻归零消除常量anchor但不掩盖动态差异。
            own=[]; aligned=[]; aligned_xy=[]
            for r in pp:
                own.append(((r['xy'][1]-origin['xy'][1])-(r['old_xy'][1]-old_origin['xy'][1]))*r['scale'])
                delta=(r['xy']-r['old_xy'])-(pp[0]['xy']-pp[0]['old_xy'])
                aligned.append(delta[1]*r['scale']); aligned_xy.append(float(np.linalg.norm(delta)))
            m[label]={'paired':len(pp),'common_anchor_frame':pp[0]['frame_id'] if pp else None,'own_first_dy_difference_mm':stats(own),'common_frame_dy_difference_mm':stats(aligned),'common_frame_xy_difference_px':stats(aligned_xy),'initial_baseline_minus_old_ecc_xy_px':clean(pp[0]['xy']-pp[0]['old_xy']) if pp else None}
    assert digest(baseline)==before, 'baseline被修改'
    result={'video':item['video'],'source_video':str(video),'decoded_frames':frames,'expected_frames':item['source']['decoded_frames'],'complete':frames==item['source']['decoded_frames'],'baseline_sha256':before,'baseline_unchanged':True,'targets':metrics,'invariant_violations':violations,'new_instance_per_video':True}
    save(target/'metrics.json',result)
    print('片段完成',item['video'],json.dumps(clean(metrics),ensure_ascii=False),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--boundaries-only',action='store_true'); args=parser.parse_args()
    if not MODULE.is_file():
        print('模块尚未就绪；不重试，请模块落地后重新运行。',flush=True); return 2
    spec=importlib.util.spec_from_file_location('production_continuous_validation_module',MODULE)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cv2.setNumThreads(1)
    output=ROOT/'output'/('production_continuous_validation_20261204_'+datetime.now().strftime('%H%M%S'))
    output.mkdir(exist_ok=False)
    summary={'created_at':datetime.now().astimezone().isoformat(),'output':str(output),'module_sha256_before':digest(MODULE),'method':'生产首个可靠baseline固定模板，零anchor；不使用离线X几何anchor；12段逐源帧重新统计','displacement_comparison':'各自首finite输出/旧首PASS归零，以及共同首配对时刻归零，分别统计全部finite和可靠输出；不是精度真值','boundaries':boundaries(mod),'videos':[]}
    save(output/'boundary_tests.json',summary['boundaries']); save(output/'summary.json',summary)
    print('输出目录',output,flush=True); print('边界测试',json.dumps(summary['boundaries'],ensure_ascii=False),flush=True)
    if not args.boundaries_only:
        items=json.loads((OLD/'summary.json').read_text(encoding='utf-8'))['videos']
        assert len(items)==12
        for item in items:
            try: result=replay(mod,item,output); result['status']='ok'
            except Exception as exc: result={'video':item['video'],'status':'failed','error':str(exc),'traceback':traceback.format_exc()}; print(result['traceback'],flush=True)
            summary['videos'].append(result); save(output/'summary.json',summary)
    totals=Counter(); sources=Counter(); quality=Counter()
    for v in summary['videos']:
        for m in v.get('targets',{}).values():
            for key in ('total','finite','reliable','degraded','held','measurement_valid'): totals[key]+=m[key]
            sources.update(m['sources']); quality.update(m['qualities'])
    summary.update(totals=dict(totals),sources=dict(sources),qualities=dict(quality),module_sha256_after=digest(MODULE),finished_at=datetime.now().astimezone().isoformat())
    summary['module_unchanged']=summary['module_sha256_before']==summary['module_sha256_after']
    summary['passed']=summary['boundaries']['passed'] and summary['module_unchanged'] and all(v.get('complete') and not v.get('invariant_violations') for v in summary['videos']) and all(v['status']=='ok' for v in summary['videos'])
    save(output/'summary.json',summary)
    print('最终摘要',json.dumps(clean({k:v for k,v in summary.items() if k not in ('videos','boundaries')}),ensure_ascii=False),flush=True)
    return 0 if summary['passed'] else 1


if __name__=='__main__': sys.exit(main())
