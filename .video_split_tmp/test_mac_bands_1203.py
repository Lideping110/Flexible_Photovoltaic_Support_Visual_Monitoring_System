"""Isolated MAC-band experiment; production sources are never edited."""
import copy
import hashlib
import importlib.util
import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import marker_subpixel_tracker.gate_core as g
from utils.cable_force import load_force_config

MAC_MIN = .8


def matched_subwindows(x, nsub, fs, f, vectors, singular, band, i, vector, p):
    # At each neighbouring bin choose the most similar vector across BOTH branches.
    # Stop at a MAC break; do not grow across an unrelated modal vector.
    ids = [i]
    for direction in (-1, 1):
        j = i + direction
        while 0 <= j < len(f) and band[j] and abs(f[j]/f[i]-1) <= .15:
            scores = [g.complex_mac(vector, vectors[j, :, b]) for b in range(2)]
            if max(scores) < MAC_MIN:
                break
            ids.append(j)
            j += direction
    df = f[1]-f[0]
    lo = max(p['f_min_hz'], min(f[ids]) - df/2, f[i]*.85)
    hi = min(p['f_max_hz'], max(f[ids]) + df/2, f[i]*1.15)
    stable, values = [], []
    for a, b in zip(np.array_split(x[0], nsub), np.array_split(x[1], nsub)):
        z = np.array([np.fft.rfft((v-v.mean())*np.hanning(len(v))) for v in (a,b)])
        sf = np.fft.rfftfreq(len(a), 1/fs)
        matrix = z[:, None, :] * np.conj(z[None, :, :])
        ev, vec = np.linalg.eigh(np.moveaxis(matrix, -1, 0))
        power = np.abs(np.conj(vector) @ z)**2
        peaks = np.where((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:]))[0]+1
        choices = []
        for j in peaks:
            # Judge the protected refined peak, never its coarse FFT bin.
            value = float(g.fg.refine_logparabola(sf, power, j))
            if not lo <= value <= hi:
                continue
            if g.complex_mac(vector, vec[j, :, -1]) < MAC_MIN:
                continue
            if power[j] <= p['peak_ratio_min']*max(float(np.median(power)), 1e-20):
                continue
            choices.append((power[j], value))
        value = max(choices)[1] if choices else None
        values.append(value)
        if value is not None:
            stable.append(value)
    return stable, values, [float(lo), float(hi)]


spec = importlib.util.spec_from_file_location('batch', ROOT/'.video_split_tmp/run_video_frequency_1203.py')
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)
source = inspect.getsource(g.evaluate_pair)
start = source.index('            stable, sub_freqs = [], []')
end = source.index('            cv = ', start)
source = source[:start] + '''            stable, sub_freqs, mac_band = matched_subwindows(
                x, nsub, fs, f, vectors, singular, band, i, vector, p)
''' + source[end:]
source = source.replace('candidate = dict(f_hz=refined,', 'candidate = dict(mac_band_hz=mac_band, f_hz=refined,')
namespace = dict(g.__dict__, matched_subwindows=matched_subwindows)
exec(source, namespace)
experimental = namespace['evaluate_pair']
production = g.evaluate_pair


def synthetic_checks():
    global MAC_MIN
    from test_paired_force import rows, T
    p = load_force_config()['paired_model']
    y = np.sin(2*np.pi*2*T)
    for sign in (1, -1):
        r = experimental(rows(y), rows(sign*y, 'M2'), p, 30)
        assert r['valid'], (sign, r['reason'])
        assert abs(r['f1_hz']-2) < .01
    a = np.sin(2*np.pi*1.6*T)
    b = np.sin(2*np.pi*2.6*T)
    r = experimental(rows(a+b), rows(a-b, 'M2'), p, 30)
    assert r['reason'] == 'ambiguous_joint_peaks', r['reason']
    print('SYNTHETIC same/opposite/two-real-modes PASS', flush=True)


def main():
    global MAC_MIN
    paths = [ROOT/'marker_subpixel_tracker/gate_core.py', ROOT/'marker_subpixel_tracker/spectrum.py', ROOT/'cable_force.yaml']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    synthetic_checks()
    src = ROOT/'output/main_video_frequency_1203_20261207_174333'
    original = json.loads((src/'summary.json').read_text(encoding='utf-8'))
    out = ROOT/'output/mac_band_experiment_20261208_085013'
    assert (out/'mac_0.8').is_dir()
    previous = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    print('OUTPUT', out, flush=True)
    import yaml
    import matplotlib.pyplot as plt
    results = previous['results']
    for threshold in (.8,):
        MAC_MIN = threshold
        profile = out/f'mac_{threshold:g}'
        assert profile.is_dir()
        stats, changes, items = {}, [], []
        g.evaluate_pair = experimental
        try:
            for old in original['videos']:
                target = profile/Path(old['video']).with_suffix('')
                assert target.is_dir()
                cfg = yaml.safe_load((Path(old['folder'])/'config.yaml').read_text(encoding='utf-8'))
                rr = batch.replay(batch.readrows(Path(old['camera'])/'displacement.jsonl'),old['fps'],cfg,30,target)
                baseline = {(r['pid'],r['axis'],r['t0']):r for r in batch.readrows(Path(old['folder'])/'spectrum_30s.jsonl')}
                st = stats.setdefault(old['group'], dict(total=0,before=0,after=0,gained=0,lost=0,frequency_changed=0,before_ambiguous=0,after_ambiguous=0))
                for r in rr:
                    if r['axis'] != 'joint' or not r.get('complete_window'):
                        continue
                    prev = baseline[r['pid'],r['axis'],r['t0']]
                    a,b = prev['valid'],r['valid']
                    st['total']+=1; st['before']+=a; st['after']+=b
                    st['gained']+=not a and b; st['lost']+=a and not b
                    st['frequency_changed']+=a and b and prev['f1_hz'] != r['f1_hz']
                    st['before_ambiguous']+=prev['reason']=='ambiguous_joint_peaks'
                    st['after_ambiguous']+=r['reason']=='ambiguous_joint_peaks'
                    if (a,prev['f1_hz']) != (b,r['f1_hz']):
                        changes.append(dict(video=old['video'],pid=r['pid'],t0=r['t0'],before_f1=prev['f1_hz'],after_f1=r['f1_hz'],before_reason=prev['reason'],after_reason=r['reason'],before_candidates=prev['credible_vibration_candidates'],after_candidates=r['credible_vibration_candidates']))
                item=copy.deepcopy(old); item['folder']=str(target); items.append(item)
        finally:
            g.evaluate_pair = production
        images=[]
        if threshold == .8:
            original_title = plt.Figure.suptitle
            def title(fig, text, *args, **kwargs):
                text = text.replace('S1/S2同相联合主频', 'S1/S2联合主频')
                return original_title(fig, text+'\n离线试验：MAC0.8；插值后判频带；相干0.7；未改主线；跟踪仅诊断', *args, **kwargs)
            plt.Figure.suptitle = title
            try:
                images=[batch.plot_group(profile,group,[i for i in items if i['group']==group],30) for group in ('front','front2','back','back2')]
            finally:
                plt.Figure.suptitle = original_title
        results[str(threshold)] = dict(statistics=stats,changes=changes,images=images,frequency_band_check='after_protected_interpolation')
        for legacy in ('0.7', '0.9'):
            results[legacy]['frequency_band_check'] = 'legacy_coarse_bin_then_interpolation_not_rerun'
        batch.save(profile/'summary.json',dict(mac_min=threshold,statistics=stats,changes=changes,images=images,videos=items))
        print('RESULT',threshold,json.dumps(stats),flush=True)
    assert hashes == {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    batch.save(out/'summary.json',dict(test_only=True,production_unchanged=True,source=str(src),method='MAC bounded frequency neighbourhood; subwindow local peak + complex vector matching; existing causal tracker diagnostic only; no automatic target-branch choice; not full EFDD',results=results))
    print('COMPLETE',out,flush=True)


if __name__ == '__main__':
    main()
