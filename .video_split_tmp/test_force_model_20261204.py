"""Regression for force state, spectrum pipeline, source timing and UI payload."""
import sys
from pathlib import Path
from queue import Queue
from threading import Event
import json
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.cable_force import load_force_config, ForceEstimator, frequency_force_kN
from marker_subpixel_tracker.spectrum import run_spectrum_analyzer, _segment_spectrum
from marker_subpixel_tracker.gate_core import load_gate_config
from utils.common import SENTINEL

p = load_force_config()
assert p['L_m'] == 16.81379 and p['mu_kg_m'] == 16.09
assert abs(frequency_force_kN(2, p['L_m'], p['mu_kg_m']) - 72.7791978352) < 1e-6

def samples(d):
    return [dict(dy_mm=d, frame_id=i, continuous=True, measurement_valid=True) for i in range(600)]
e = ForceEstimator(p)
assert e.update(None, samples(0), 30)['cable_force_kN'] == 60
assert e.update(None, samples(5), 60)['cable_force_kN'] == 50
assert e.update(None, samples(3), 90)['cable_force_kN'] == 50
assert e.update(None, samples(4), 120)['cable_force_kN'] == round(1500/29, 6)
assert e.update(None, samples(4), 150)['force_held']
bad = samples(10)
for s in bad: s['measurement_valid'] = False
assert e.update(None, bad, 180)['deflection_mm'] is None
assert e.update(2, bad, 210)['force_source'] == 'frequency_model'
assert e.update(None, samples(-2), 240)['deflection_mm'] == 0

# Source clock corrects deliberate 8% receive-clock scale error, plus small missing gaps.
fids = np.delete(np.arange(600), [60, 110, 200])
t = fids / 20
z = np.sin(2*np.pi*2*t)
r = _segment_spectrum(t/1.08, z, 5, meta={'frame_id':fids.tolist(), 'source_fps':20})
assert abs(r['f1_hz'] - 2) < .01, r
cfg = load_gate_config('video_calibration/marker_cam_01_calib.json')
r = _segment_spectrum(t/1.08, z*2, 5, cfg=cfg,
    meta={'frame_id':fids.tolist(), 'source_fps':20,
          'continuous':[True]*len(t), 'raw_track_id':[1]*len(t)})
assert r['valid'] and abs(r['f1_hz']-2)<.02, r

# Real analyzer: two completed windows, dy-only force; static fallback if no peak.
q, out = Queue(), Queue()
for i in range(1200):
    offset = 5 if i < 600 else 3
    q.put(dict(cam_id='cam',pid='M1', t=i/20, frame_id=i,source_fps=20,
               dx_mm=0.,dy_mm=float(offset),dx_px=0.,dy_px=float(offset),
               continuous=True,measurement_valid=True,raw_track_id=1,source='ecc_fixed'))
q.put(SENTINEL)
run_spectrum_analyzer(30,5,32,q,out,Event(),min_span_s=10)
rows=[]
while not out.empty():
    m=out.get()
    if m.get('kind')=='spectrum' and m['data']['axis']=='dy': rows.append(m['data'])
assert len(rows)==2 and rows[0]['cable_force_kN']==50 and rows[1]['cable_force_kN']==50, rows
assert rows[1]['force_reason']=='rising_hold'

import dashboard
with tempfile.TemporaryDirectory(prefix='force_test_', dir=ROOT/'output') as td:
    d=Path(td)
    with (d/'displacement.jsonl').open('w',encoding='utf8') as f:
        for i in range(1200):
            f.write(json.dumps(dict(pid='M1',ts=i/20,frame_id=i,cum_dx_mm=0,
                                   cum_dy_mm=5 if i<600 else 3,mm_per_px=1))+'\n')
    with (d/'spectrum.jsonl').open('w',encoding='utf8') as f:
        for row in rows: f.write(json.dumps(row)+'\n')
    result=dashboard._marker_window(d,window_s=30,flush=True)
    assert result['analysis']['M1']['cable_force_kN']==50, result
    assert result['analysis']['M1']['force_source']=='held'
html=dashboard.build_html([],[])
assert '索力(kN' in html and '初始索力(相对)' not in html
from sensor_data.accelerometer import frequency_gate as fg
params=fg.merge_params({'calib':str(ROOT/'sensor_data/accelerometer/wt901_front.json')})
assert params['L_m']==p['L_m'] and params['mu_kg_m']==p['mu_kg_m']
print('PASS: force model, original-anchor/no-compounding, hold/rising/invalid, source-clock/gaps, calibrated spectrum, analyzer, dashboard, sensor config')
