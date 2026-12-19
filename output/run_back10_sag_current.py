"""Isolated full video rerun and plain-text audit summary."""
from pathlib import Path
from datetime import datetime
import subprocess
import sys
import os
import copy
import json
import math
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.cable_force import load_force_config, CableStatics
BASE = ROOT/'output'/('back10_sag_full_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
BASE.mkdir(exist_ok=False)
config = yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf-8'))
force_doc = (ROOT/'cable_force.yaml').read_text(encoding='utf-8')
(BASE/'cable_force.yaml').write_text(force_doc, encoding='utf-8')
params = load_force_config(BASE/'cable_force.yaml')
inputs = sorted((ROOT/'marker_video/1203/back').glob('*.mp4'))
if len(inputs) != 10:
    raise RuntimeError(f'Expected ten videos, found {len(inputs)}')
results = []
env = dict(os.environ)
env.pop('PYTHONPATH', None)
print('OUTPUT', BASE, flush=True)
for index, video in enumerate(inputs, 1):
    directory = BASE/video.stem
    directory.mkdir()
    cfg = copy.deepcopy(config)
    camera = next(copy.deepcopy(c) for c in cfg['cameras'] if c['id']=='marker_cam_01')
    camera.update(url=str(video), enabled=True)
    cfg['cameras'] = [camera]
    cfg['runtime']['output_dir'] = str(directory/'run')
    cfg['runtime']['display'] = False
    cfg['marker']['cable_force_config'] = str(BASE/'cable_force.yaml')
    cfg_path = directory/'config.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
    print('START', index, video.name, flush=True)
    with (directory/'run.log').open('w', encoding='utf-8') as log:
        run = subprocess.run([sys.executable, str(ROOT/'main.py'), '--config', str(cfg_path),
                              '--refresh-init', '--no-dashboard'], cwd=ROOT, env=env,
                             stdout=log, stderr=subprocess.STDOUT)
    record = dict(video=video.name, exit_code=run.returncode, windows=[])
    spec_path = directory/'run/marker/marker_cam_01/spectrum.jsonl'
    if run.returncode == 0 and spec_path.exists():
        for line in spec_path.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            # Recorder may wrap messages; support either schema explicitly.
            r = r.get('data', r)
            if r.get('axis') != 'joint':
                continue
            span = next(s for s in params['paired_spans'] if s['id']==r['pid'])
            model = CableStatics(params['static_model'], span['L_m'])
            offsets = r.get('offsets_mm') or [None, None]
            valid = r.get('static_valid_sides', [False, False])
            sides = {}
            for i, pid in enumerate((span['low'], span['high'])):
                absolute = model.initial['installed']['sag_mm']+offsets[i] if offsets[i] is not None else None
                direct = None
                if valid[i] and absolute is not None:
                    try:
                        direct = model.invert_sag(absolute)['horizontal_force_kN']
                    except ValueError:
                        pass
                sides[pid] = dict(offset_mm=offsets[i], absolute_sag_mm=absolute,
                                  current_window_sag_force_kN=direct,
                                  displayed_sag_state=r.get('sag_forces', {}).get(pid))
            forces = [s['current_window_sag_force_kN'] for s in sides.values()]
            total = sum(forces) if all(v is not None for v in forces) else None
            reference = math.sqrt(total*1000/(4*params['paired_model']['mu_total_kg_m']*span['L_m']**2)) if total else None
            if r.get('sag_reference_frequency_hz') is not None and not math.isclose(reference, r['sag_reference_frequency_hz'], abs_tol=1e-9):
                raise AssertionError('Reference frequency mismatch')
            record['windows'].append(dict(span=r['pid'], t0=r['t0'], t1=r['t1'],
                complete=r.get('complete_window'), sides=sides, sag_total_kN=total,
                sag_reference_hz=reference, selected_hz=r.get('target_frequency_hz'),
                new_frequency_force_kN=None if r.get('force_held') else r.get('frequency_force_kN'),
                displayed_frequency_force_kN=r.get('frequency_force_kN'),
                held=r.get('force_held'), reason=r.get('reason'), amplitudes_mm=r.get('amplitudes_mm')))
    results.append(record)
    (BASE/'summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    def fmt(v):
        return '—' if v is None else f'{v:.4f}'
    text = ['# back十段视频全链重跑结果', '',
            '口径：30秒固定窗；力为水平力kN，垂度mm，频率Hz。裸索预拉力57.6kN。',
            '逐索力为本窗绝对垂度直接逆解，不使用±5mm死区保持值；保持值不算本窗新结果。',
            '同相≤25°、垂度参考±10%；200mm、基础质量/相干性/显著性门保留；固定频带与子窗/跨窗匹配停用。',
            '模型估算，非一阶认证。来源为各视频子目录run/marker/marker_cam_01/spectrum.jsonl。', '']
    for rec in results:
        text += [f"## {rec['video']}（退出码{rec['exit_code']}）", '',
                 '| 窗口s | 跨 | 低侧分索力kN | 高侧分索力kN | 垂度合力kN | 参考Hz | 选中Hz | 本窗频率合力kN | 状态 |',
                 '|---|---|---:|---:|---:|---:|---:|---:|---|']
        for w in rec['windows']:
            values = [s['current_window_sag_force_kN'] for s in w['sides'].values()]
            text.append(f"| {w['t0']:g}–{w['t1']:g} | {w['span']} | {fmt(values[0])} | {fmt(values[1])} | {fmt(w['sag_total_kN'])} | {fmt(w['sag_reference_hz'])} | {fmt(w['selected_hz'])} | {fmt(w['new_frequency_force_kN'])} | {w['reason']} |")
        text.append('')
    (BASE/'逐窗索力汇总.md').write_text('\n'.join(text), encoding='utf-8')
    print('DONE', index, video.name, 'exit', run.returncode, 'windows', len(record['windows']), flush=True)
print('FINISHED', BASE, flush=True)
if any(r['exit_code'] or not r['windows'] for r in results):
    raise RuntimeError('One or more videos failed or produced no joint windows')
