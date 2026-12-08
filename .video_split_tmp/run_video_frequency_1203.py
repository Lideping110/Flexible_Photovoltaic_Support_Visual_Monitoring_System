"""Real main video measurements, then production spectrum replay at 15s/30s."""
import copy
import json
import os
import subprocess
import sys
import threading
import queue
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from marker_subpixel_tracker.spectrum import run_spectrum_analyzer
from marker_subpixel_tracker.gate_core import load_gate_config
from utils.common import SENTINEL

plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False})


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def readrows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def replay(rows, fps, config, window, target):
    iq, oq = queue.Queue(), queue.Queue()
    for r in rows:
        if any(r.get(k) is None for k in ('cum_dx_mm','cum_dy_mm')):
            continue
        iq.put({**r, 'cam_id':'marker_cam_01', 't':r['frame_id']/fps,
                'source_fps':fps, 'dx_mm':r['cum_dx_mm'], 'dy_mm':r['cum_dy_mm'],
                'dx_px':r.get('cum_dx_px'), 'dy_px':r.get('cum_dy_px')})
    iq.put({'kind':'camera_done', 'cam_id':'marker_cam_01'})
    iq.put(SENTINEL)
    fft = config['marker']['fft']
    gate = load_gate_config(fft['calib']) if fft.get('calib') else None
    run_spectrum_analyzer(window, fft['snr'], fft['min_samples'], iq, oq,
                          threading.Event(), min_span_s=fft.get('min_span_s'),
                          gate_config=gate)
    spectra = [m['data'] for m in list(oq.queue) if m['kind']=='spectrum']
    from marker_subpixel_tracker.target_branch import offline_backtrack
    spectra = offline_backtrack(spectra)
    (target/f'spectrum_{window}s.jsonl').write_text(
        ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in spectra), encoding='utf-8')
    return spectra


def plot_group(out, group, items, window):
    columns = ['M1','M2','S1'] if group in ('front2','back2') else ['M1','M2','M3','M4','S1','S2']
    fig, axes = plt.subplots(len(items),len(columns),figsize=(5.8*len(columns),3.1*len(items)+1.5),squeeze=False,dpi=130)
    for i,item in enumerate(items):
        rows=readrows(Path(item['camera'])/'displacement.jsonl')
        spectra=readrows(Path(item['folder'])/f'spectrum_{window}s.jsonl')
        for j,pid in enumerate(columns):
            ax=axes[i,j]
            members=[pid] if pid.startswith('M') else (['M1','M2'] if pid=='S1' else ['M3','M4'])
            for member in members:
                rr=[r for r in rows if r['pid']==member]
                ax.plot([r['frame_id']/item['fps'] for r in rr],
                        [r.get('cum_dy_mm',np.nan) for r in rr],lw=.65,label=member)
            axis='dy' if pid.startswith('M') else 'joint'
            selected=[r for r in spectra if r['pid']==pid and r['axis']==axis]
            if not selected:
                ax.text(.5,.5,'无目标/无频谱记录',transform=ax.transAxes,ha='center')
            for k,r in enumerate(selected):
                valid=r.get('valid',r.get('f1_hz') is not None)
                f=r.get('f1_hz') if valid else None
                color='#218c44' if f is not None else '#bb3535'
                a,b=r['t0'],r['t1']
                ax.axvspan(a,b,color=color,alpha=.08)
                reason=r.get('reason') or r.get('gate_reason') or '无有效频率'
                label=f'{a:g}–{b:.1f}s\n{f:.3f} Hz' if f is not None else f'{a:g}–{b:.1f}s\n未通过: {reason}'
                retrospective = r.get('offline_target_frequency_hz')
                if retrospective is not None:
                    label = f'{a:g}–{b:.1f}s\n回溯目标 {retrospective:.3f} Hz（在线未定）'
                elif axis == 'joint' and f is None and r.get('credible_vibration_candidates'):
                    peaks = ', '.join(f"{c['f_hz']:.3f}" for c in r['credible_vibration_candidates'])
                    label += '\n候选: '+peaks+' Hz'
                ax.text(.02,.98-k*.19,label,transform=ax.transAxes,va='top',fontsize=6.5,color=color,
                        bbox={'facecolor':'white','alpha':.75,'edgecolor':'none'})
            ax.set_title(f"{Path(item['video']).stem} | {pid}",fontsize=8)
            ax.set_xlabel('视频相对时间(s)',fontsize=7)
            ax.set_ylabel('累计dy(mm)',fontsize=7)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=.2)
            if len(members)>1: ax.legend(loc='lower right',fontsize=6)
    fig.suptitle(f'{group} | {window}s固定窗 | 当前main逐帧位移 + 生产频谱链\nM1–M4独立dy主频；S1/S2联合主频＋目标选择；MAC0.8；回溯单独标注（非振型认证）',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.95))
    dest=out/f'{group}_{window}s_frequency.png'
    fig.savefig(dest)
    plt.close(fig)
    return str(dest)


def main(windows=(30,15)):
    out=ROOT/'output'/('main_video_frequency_1203_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    print('OUTPUT',out,flush=True)
    cfg=yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))
    videos=sorted((ROOT/'babiao/1203').rglob('*.mp4'))
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    env['PYTHONDONTWRITEBYTECODE']='1'
    items=[]
    import cv2
    for n,video in enumerate(videos,1):
        rel=video.relative_to(ROOT/'babiao/1203')
        target=out/rel.with_suffix('')
        target.mkdir(parents=True)
        config=copy.deepcopy(cfg)
        for cam in config['cameras']:
            cam['enabled']=cam['id']=='marker_cam_01'
            if cam['enabled']: cam['url']=str(video)
        config['runtime']['output_dir']=str(target/'main_output')
        config['runtime']['display']=False
        config['marker']['fft']['window_s']=30.0
        cp=target/'config.yaml'
        cp.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
        cap=cv2.VideoCapture(str(video))
        fps=cap.get(cv2.CAP_PROP_FPS)
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        print(f'BEGIN {n}/{len(videos)} {rel}',flush=True)
        with (target/'main.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-B',str(ROOT/'main.py'),
                                   '--config',str(cp),'--refresh-init','--no-dashboard'],cwd=ROOT,env=env,
                                  stdout=log,stderr=subprocess.STDOUT)
        if result.returncode: raise RuntimeError(f'main failed: {rel}; see {target}/main.log')
        camera=target/'main_output/marker/marker_cam_01'
        assert (camera/'.rec_done').exists(), 'Recorder not finished'
        rows=readrows(camera/'displacement.jsonl')
        pids=[r['pid'] for r in json.loads((camera/'init/init_state.json').read_text(encoding='utf-8'))['targets']]
        counts=Counter(r['pid'] for r in rows)
        assert len({(r['pid'],r['frame_id']) for r in rows})==len(rows)
        item={'video':str(rel),'group':rel.parts[0],'folder':str(target),'camera':str(camera),
              'fps':fps,'frames':frames,'initialized_pids':pids,'counts':dict(counts),
              'missing_initialized_records':frames*len(pids)-len(rows),'statistics':{}}
        for window in windows:
            spectra=replay(rows,fps,config,window,target)
            joint=[r for r in spectra if r['axis']=='joint']
            single=[r for r in spectra if r['axis']=='dy']
            item['statistics'][str(window)]={'joint_records':len(joint),'joint_valid':sum(r['valid'] for r in joint),
                'joint_reasons':dict(Counter(r['reason'] for r in joint)),
                'single_records':len(single),'single_valid':sum(r.get('f1_hz') is not None for r in single)}
        items.append(item)
        save(out/'summary.json',{'status':'running','videos':items})
        print(f'DONE {n}/{len(videos)} {rel} {item["statistics"]}',flush=True)
    images=[]
    for group in sorted({i['group'] for i in items}):
        for window in windows:
            images.append(plot_group(out,group,[i for i in items if i['group']==group],window))
    summary={'status':'completed','real_main_runs':len(items),'windows':list(windows),
             'method':'main measurement + same production spectrum analyzer replay at '+'/'.join(str(w) for w in windows)+'s',
             'images':images,'videos':items}
    save(out/'summary.json',summary)
    print('COMPLETE',out,flush=True)


def replay_fixedsub_15s():
    source = ROOT/'output/main_video_frequency_1203_20261205_111347/summary.json'
    original = json.loads(source.read_text(encoding='utf-8'))
    out = ROOT/'output'/('video_frequency_1203_15s_fixedsub_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    items = []
    for old in original['videos']:
        item = copy.deepcopy(old)
        target = out/Path(item['video']).with_suffix('')
        target.mkdir(parents=True)
        config = yaml.safe_load((Path(old['folder'])/'config.yaml').read_text(encoding='utf-8'))
        spectra = replay(readrows(Path(item['camera'])/'displacement.jsonl'), item['fps'], config, 15, target)
        if item['group'] in ('front2','back2'):
            spectra = [r for r in spectra if r['pid'] not in ('M3','M4','S2')]
            (target/'spectrum_15s.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in spectra),encoding='utf-8')
        item['folder'] = str(target)
        item['statistics'] = {'15': {'single_valid':sum(r.get('f1_hz') is not None for r in spectra if r['axis']=='dy'),
                                     'joint_valid':sum(r['valid'] for r in spectra if r['axis']=='joint')}}
        items.append(item)
        print('DONE',item['video'],item['statistics'],flush=True)
    images = [plot_group(out,g,[i for i in items if i['group']==g],15) for g in sorted({i['group'] for i in items})]
    save(out/'summary.json',dict(status='completed',source=str(source),method='same main displacement replay; fixed 7.5s subwindows x2; main Welch 8s',videos=items,images=images))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':
    if '--replay-fixedsub-15s' in sys.argv:
        replay_fixedsub_15s()
    elif '--30s-only' in sys.argv:
        main(windows=(30,))
    else:
        main()
