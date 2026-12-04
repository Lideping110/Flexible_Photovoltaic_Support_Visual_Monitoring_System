import sys,json,copy,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from marker_subpixel_tracker import gate_core as gc
paths=[ROOT/'config.yaml',ROOT/'marker_subpixel_tracker/gate_core.py',ROOT/'video_calibration/marker_cam_01_calib.json',ROOT/'output/marker/marker_cam_01/displacement.jsonl']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p):sha(p) for p in paths}
rows=[json.loads(l) for l in paths[-1].read_text(encoding='utf-8').splitlines()]
base=gc.load_gate_config(str(paths[2])); assert base
results=[]
for W,ns in [(30,4),(15,2),(15,4)]:
 cfg=copy.deepcopy(base); cfg['params']['n_sub']=ns; cfg['params']['window_s']=W
 for pid in sorted({r['pid'] for r in rows}):
  for seg in range(120//W):
   rr=sorted([r for r in rows if r['pid']==pid and seg*W<=r['ts']<(seg+1)*W],key=lambda r:r['ts'])
   assert len(rr)==W*20
   t=np.array([r['ts'] for r in rr]); meta={k:[r[k] for r in rr] for k in ['frame_id','raw_track_id','continuous']}
   for axis in ['dx','dy']:
    mm=np.array([r['cum_'+axis+'_mm'] for r in rr]); px=mm/np.array([r['mm_per_px'] for r in rr])
    ev=gc.evaluate_window(t,px,mm,5,cfg=cfg,meta=meta,window_s=W,min_samples=32,min_span_s=10)
    sp=gc._spectrum(t,px,cfg['params'],None); subs=[]
    for k in range(ns):
     part=sp['x'][int(k*len(t)/ns):int((k+1)*len(t)/ns)]
     sf,power=gc.fg.welch_psd(part,sp['fs'],min(sp['nperseg'],len(part)))
     fraw=sp['f1_raw']; band=(sf>=fraw*(1-cfg['params'].get('g2_band_frac',.3)))&(sf<=fraw*(1+cfg['params'].get('g2_band_frac',.3)))
     med=float(np.median(power[(sf>=sp['lo'])&(sf<=sp['hi'])])); i=int(np.argmax(np.where(band,power,-np.inf)))
     ok=med>0 and power[i]>=cfg['params'].get('g2_sub_ratio',5)*med
     value=float(gc.fg.refine_logparabola(sf,power,i))
     subs.append({'t0':seg*W+k*W/ns,'raw_hz':float(sf[i]),'refined_hz':value,'accepted':bool(ok),'local_max':bool(0<i<len(power)-1 and power[i]>=power[i-1] and power[i]>=power[i+1])})
    results.append({'window':W,'n_sub':ns,'pid':pid,'axis':axis,'t0':seg*W,'t1':(seg+1)*W,'valid':ev['valid'],'f1_hz':ev['f1_hz'],'reason':ev['reason'],'gates':ev['gates'],'subs':subs})
# Check 30s baseline against saved production records.
prod=[json.loads(l) for l in (ROOT/'output/marker/marker_cam_01/spectrum.jsonl').read_text(encoding='utf-8').splitlines()]
for x in results:
 if x['window']!=30: continue
 p=next(p for p in prod if p['pid']==x['pid'] and p['axis']==x['axis'] and p['t0']==x['t0'])
 a,b=x['gates']['G2'],p['gates']['G2']
 assert a['pass']==b['pass'] and a['n_sub_valid']==b['n_sub_valid'] and abs(a['cv']-b['cv'])<=0.00002,(x,p)
 assert (x['f1_hz'] is None)==(p['f1_hz'] is None)
 if x['f1_hz'] is not None: assert abs(x['f1_hz']-p['f1_hz'])<1e-6
assert all(sha(p)==before[str(p)] for p in paths)
out=ROOT/'output/window_15s_offline_test.json'
assert not out.exists()
out.write_text(json.dumps({'source_hashes':before,'baseline_matches':True,'results':results},ensure_ascii=False,indent=2),encoding='utf-8')
for W,ns in [(30,4),(15,2),(15,4)]:
 print('\nSETTING',W,ns)
 for pid in ['M1','M2','M3','M4']:
  a=[r for r in results if r['window']==W and r['n_sub']==ns and r['pid']==pid]
  print(pid,'valid axis-windows',sum(r['valid'] for r in a),'/',len(a),'valid time windows',len({r['t0'] for r in a if r['valid']}))
 for r in results:
  if r['window']==W and r['n_sub']==ns and r['pid']=='M3':
   print(r['t0'],r['t1'],r['axis'],'valid',r['valid'],'f',r['f1_hz'],'cv',r['gates']['G2']['cv'],r['reason'],'subs',[(round(s['raw_hz'],3),round(s['refined_hz'],3),s['accepted'],s['local_max']) for s in r['subs']])
print('BASELINE MATCHES; INPUTS UNCHANGED; SAVED',out)
