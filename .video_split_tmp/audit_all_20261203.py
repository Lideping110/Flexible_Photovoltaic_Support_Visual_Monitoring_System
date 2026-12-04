# -*- coding: utf-8 -*-
"""仅审计既有产物，不导入或运行生产算法。"""
import json
import hashlib
import math
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/batch_baseline_ecc_20261203_185123'
plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False, 'path.simplify': False, 'font.size': 10})
def load(p):
    return json.loads(p.read_text(encoding='utf-8'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)
def rms(v):
    return float(np.sqrt(np.mean(np.square(v)))) if len(v) else None

audit_path = OUT / 'quality_audit_all.json'
png_path = OUT / 'all_videos_dy_overview.png'
# 显式修图模式只重画总览，原审计JSON和逐帧数据保持只读。
import sys
if '--repair-overview' in sys.argv:
    import shutil
    review = OUT / 'review/ecc_failure_diagnosis_20261203'
    assert review.parent.is_dir()
    review.mkdir(exist_ok=True)
    rename_titles = '--video-names' in sys.argv
    backup = review / ('all_videos_dy_overview_before_video_names.png' if rename_titles else 'all_videos_dy_overview_before_rug.png')
    if png_path.exists() and not backup.exists():
        shutil.copy2(png_path, backup)
    summary = load(OUT / 'summary.json')
    fig, axes = plt.subplots(12, 4, figsize=(24, 36), dpi=130)
    fig.subplots_adjust(left=.115, right=.985, bottom=.025, top=.965, hspace=.65, wspace=.27)
    counts = {}
    for i, video in enumerate(summary['videos']):
        groups = {f'M{j}': [] for j in range(1, 5)}
        for line in (OUT / video['folder'] / 'per_frame_results.jsonl').open(encoding='utf-8'):
            r = json.loads(line)
            groups[r['pid']].append(r)
        counts[video['folder']] = {}
        for j, (pid, rows) in enumerate(groups.items()):
            ax = axes[i, j]
            t = [r['time_s'] for r in rows]
            b = [r['baseline_dy_mm'] if finite(r.get('baseline_dy_mm')) else np.nan for r in rows]
            e = [r['ecc_dy_mm'] if r['ecc']['ok'] and finite(r.get('ecc_dy_mm')) else np.nan for r in rows]
            failed_times = [r['time_s'] for r in rows if not r['ecc']['ok']]
            counts[video['folder']][pid] = len(failed_times)
            assert len(failed_times) == video['targets'][pid]['ecc_fail_including_missing']
            ax.plot(t, b, color='green', linewidth=.8, label='baseline')
            ax.plot(t, e, color='red', linewidth=.7, alpha=.85, label='ECC（失败断线）')
            ax.vlines(failed_times, .015, .12, transform=ax.get_xaxis_transform(), color='#9b168c', linewidth=.65, zorder=5, label='ECC失败/缺失（底部竖线）')
            panel_name = video['video'] if rename_titles else f'{i+1:02}'
            ax.set_title(f'{panel_name} / {pid}\nΔRMS={video["targets"][pid]["dy_difference_rms_mm"]:.3f}mm  FAIL={len(failed_times)}/{len(rows)}', fontsize=9)
            ax.set_xlabel('时间 (s)', fontsize=9)
            ax.set_ylabel('dy (mm)', fontsize=9)
            ax.grid(alpha=.23)
            ax.tick_params(labelsize=9)
            ax.legend(loc='best', fontsize=7, framealpha=.75)
        pos = axes[i, 0].get_position()
        row_name = video['video'] if rename_titles else f'{i+1:02}\n{video["video"]}'
        fig.text(.008, (pos.y0+pos.y1)/2, row_name, fontsize=9, ha='left', va='center')
    fig.suptitle('全12段 × M1–M4 原始dy总览 | baseline 绿 / ECC 红 / 失败：底部紫色竖线\n不滤波、不插值、不删尖刺；所有失败逐帧标记，与纵轴数据值无关；ΔRMS不是精度', fontsize=16)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    validation_name = 'overview_video_names_validation.json' if rename_titles else 'overview_repair_validation.json'
    (review / validation_name).write_text(json.dumps({'rows':12,'columns':4,'video_names':[v['video'] for v in summary['videos']],'panel_titles':'video filename / target' if rename_titles else 'index / target','failure_counts':counts,'total_failures':sum(sum(v.values()) for v in counts.values()),'backup':str(backup.relative_to(OUT)),'before_sha256':sha(backup),'after_sha256':sha(png_path),'reason':'子图及行标签按视频文件名命名，保留原曲线和失败标记。' if rename_titles else '旧总览仅绘制NaN断线，没有调用失败rug绘图；单段图存在独立rug调用。'}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('总览已修复，失败数', sum(sum(v.values()) for v in counts.values()))
    sys.exit(0)
assert not audit_path.exists() and not png_path.exists(), '输出已存在，请先读取而非覆盖'
protected = [p for p in OUT.rglob('*') if p.is_file() and (p.suffix in {'.json', '.jsonl'} or p.name == 'dy_displacement_comparison_full.png')]
before = {str(p.relative_to(OUT)): sha(p) for p in protected}
prior = load(OUT / 'quality_audit_01_07.json')
report = {'schema_version': 1, 'scope': {'segments': [f'{i:02}' for i in range(1, 13)], 'mode': '全12段逐行重新核查；只读既有数据；未重跑算法；未修改summary/metrics/生产代码', 'rows_read': 0}, 'definitions': {'baseline_valid': 'baseline_dy_mm有限且baseline_raw存在', 'ecc_valid': 'ecc.ok为true且ecc_dy_mm有限', 'dy_rms': '所有有限值相对各自首有效时刻的dy均方根；不是去均值标准差', 'dy_difference_rms': '仅baseline与ECC同时有效的行上sqrt(mean((ECC-baseline)^2))；不是精度错误', 'failure_gates': 'cc>0.85、translation范数<7px、RMSE<24、correlation>0.88、gradient_condition<30同时成立；分类含重叠门统计', 'exception_caveat': prior['source_code_evidence']['exception_evidence'] + prior['source_code_evidence']['exception_appearance_caveat']}, 'source_code_evidence': prior['source_code_evidence'], 'prior_audit_reference': 'quality_audit_01_07.json（仅复用证据说明，全批数据重新计算）', 'segments': {}, 'failure_events': [], 'anchor_outliers_over_1px': []}
fig, axes = plt.subplots(12, 4, figsize=(24, 36), dpi=130)
fig.subplots_adjust(left=.115, right=.985, bottom=.025, top=.965, hspace=.65, wspace=.27)
all_diff = []
gates_global = Counter()
classes_global = Counter()
issues = []
for i in range(1, 13):
    sid = f'{i:02}'
    folder = OUT / load(OUT / 'summary.json')['videos'][i-1]['folder']
    metrics = load(folder / 'metrics.json')
    anchors = load(folder / 'reference_anchor_audit.json')
    groups = {f'M{j}': [] for j in range(1, 5)}
    with (folder / 'per_frame_results.jsonl').open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row['_line'] = line_no
            groups[row['pid']].append(row)
    seg = {'source_filename': metrics['video'], 'expected_frames_per_target': metrics['source']['decoded_frames'], 'targets': {}, 'ecc_fail_count': 0}
    seg_diff = []
    for j, (pid, rows) in enumerate(groups.items()):
        n = len(rows)
        report['scope']['rows_read'] += n
        frames = [r['frame_id'] for r in rows]
        bvalid = [r for r in rows if r.get('baseline_raw') and finite(r.get('baseline_dy_mm'))]
        evalid = [r for r in rows if r['ecc']['ok'] and finite(r.get('ecc_dy_mm'))]
        paired = [r for r in evalid if finite(r.get('baseline_dy_mm'))]
        failed = [r for r in rows if not r['ecc']['ok']]
        scales = sorted({r['baseline_raw']['mm_per_px'] for r in rows if r.get('baseline_raw') and finite(r['baseline_raw'].get('mm_per_px'))})
        firstb, firste = bvalid[0], evalid[0]
        fb, fe = firstb['baseline_raw'], firste['ecc']['xy'][1]
        bd_errors = [abs(r['baseline_dy_mm'] - (r['baseline_raw']['cy'] - fb['cy']) * r['baseline_raw']['mm_per_px']) for r in bvalid]
        bc_errors = [abs(r['baseline_dy_mm'] - (r['baseline_raw']['cum_dy_mm'] - fb['cum_dy_mm'])) for r in bvalid]
        dx_errors = [abs((r['baseline_raw']['cum_dx_mm'] - fb['cum_dx_mm']) - (r['baseline_raw']['cx'] - fb['cx']) * r['baseline_raw']['mm_per_px']) for r in bvalid]
        ed_errors = [abs(r['ecc_dy_mm'] - (r['ecc']['xy'][1] - fe) * r['baseline_raw']['mm_per_px']) for r in evalid]
        diff = [r['ecc_dy_mm'] - r['baseline_dy_mm'] for r in paired]
        seg_diff.extend(diff)
        all_diff.extend(diff)
        classes, gate_counts, combinations = Counter(), Counter(), Counter()
        for r in failed:
            e = r['ecc']
            norm = float(np.linalg.norm(e['translation'])) if 'translation' in e else None
            bad = []
            for key, value, passed in [('cc_le_0_85', e.get('ecc'), lambda x: x > .85), ('translation_norm_ge_7_px', norm, lambda x: x < 7), ('template_rmse_ge_24', e.get('template_rmse'), lambda x: x < 24), ('template_correlation_le_0_88', e.get('template_correlation'), lambda x: x > .88), ('gradient_condition_ge_30', e.get('gradient_condition'), lambda x: x < 30)]:
                if finite(value) and not passed(value):
                    bad.append(key)
                    gate_counts[key] += 1
            if not r.get('baseline_raw'):
                kind = 'baseline_missing'
            elif not anchors[pid]['ok']:
                kind = 'anchor_unavailable'
            elif e.get('ecc') is None and 'translation' not in e:
                kind = 'opencv_exception_branch'
            elif bad:
                kind = 'numeric_quality_gate_failure'
            else:
                kind = 'other_or_nonfinite_failure'
            classes[kind] += 1
            combinations[kind + ' | ' + ','.join(bad)] += 1
            report['failure_events'].append({'segment': sid, 'source_filename': metrics['video'], 'pid': pid, 'frame_id': r['frame_id'], 'time_s': r['time_s'], 'jsonl_line': r['_line'], 'classification': kind, 'rejected_numeric_gates': bad, 'cc': e.get('ecc'), 'translation_norm_px': norm, 'template_rmse': e.get('template_rmse'), 'template_correlation': e.get('template_correlation'), 'gradient_condition': e.get('gradient_condition'), 'baseline_continuous': (r.get('baseline_raw') or {}).get('continuous'), 'stored_reason': e.get('reason')})
        gates_global.update(gate_counts)
        classes_global.update(classes)
        a = anchors[pid]
        accepted = [v for v in a['fits'] if v['fit']['ok'] and v['ecc']['ok']]
        anchor = np.asarray(a['anchor'])
        spread = [float(np.linalg.norm(np.asarray(v['reference_xy']) - anchor)) for v in accepted]
        for v, d in zip(accepted, spread):
            if d > 1:
                report['anchor_outliers_over_1px'].append({'segment': sid, 'pid': pid, 'frame_id': v['frame_id'], 'radius': v['radius'], 'distance_to_median_anchor_px': d, 'note': '诊断阈值1px，不是生产门限或真值精度判据'})
        calc = {'frames': n, 'baseline_missing': n-len(bvalid), 'baseline_noncontinuous': sum(not r['baseline_raw']['continuous'] for r in rows if r.get('baseline_raw')), 'ecc_pass': len(evalid), 'ecc_fail_including_missing': len(failed), 'paired_valid': len(paired), 'dy_difference_rms_mm': rms(diff), 'dy_difference_abs_max_mm': max(map(abs, diff)), 'mm_per_px_values': scales}
        matches = {k: (abs(v - metrics['targets'][pid][k]) <= 1e-10 if isinstance(v, float) else v == metrics['targets'][pid][k]) for k, v in calc.items()}
        item = {**calc, 'baseline_dy_rms_mm': rms([r['baseline_dy_mm'] for r in bvalid]), 'ecc_dy_rms_mm': rms([r['ecc_dy_mm'] for r in evalid]), 'first_baseline_valid': {'frame_id': firstb['frame_id'], 'time_s': firstb['time_s'], 'dy_mm': firstb['baseline_dy_mm']}, 'first_ecc_valid': {'frame_id': firste['frame_id'], 'time_s': firste['time_s'], 'dy_mm': firste['ecc_dy_mm']}, 'scale_constant': len(scales)==1 and all(finite((r.get('baseline_raw') or {}).get('mm_per_px')) for r in rows), 'complete_unique_frame_sequence': frames == list(range(metrics['source']['decoded_frames'])), 'time_matches_frame_over_fps': all(abs(r['time_s'] - r['frame_id']/metrics['source']['fps']) < 1e-10 for r in rows), 'baseline_cy_formula_max_abs_error_mm': max(bd_errors), 'baseline_cumulative_formula_max_abs_error_mm': max(bc_errors), 'baseline_dx_formula_max_abs_error_mm': max(dx_errors), 'ecc_dy_formula_max_abs_error_mm': max(ed_errors), 'failed_ecc_dy_all_null': all(r['ecc_dy_mm'] is None for r in failed), 'failure_classes': dict(classes), 'overlapping_rejected_gates': dict(gate_counts), 'failure_combinations': dict(combinations), 'metrics_readonly_comparison': matches, 'anchor': {'ok': a['ok'], 'frames': a['frames'], 'candidate_fits': len(a['fits']), 'valid_fits_recounted': len(accepted), 'valid_fits_matches_stored': len(accepted)==a['valid_fits'], 'spread_median_px': float(np.median(spread)), 'spread_max_px': max(spread)}}
        if not all(matches.values()):
            issues.append(sid+'/'+pid+': metrics不一致')
        seg['targets'][pid] = item
        seg['ecc_fail_count'] += len(failed)
        ax = axes[i-1, j]
        t = [r['time_s'] for r in rows]
        b = [r['baseline_dy_mm'] if finite(r.get('baseline_dy_mm')) else np.nan for r in rows]
        e = [r['ecc_dy_mm'] if r['ecc']['ok'] and finite(r.get('ecc_dy_mm')) else np.nan for r in rows]
        ax.plot(t, b, color='green', linewidth=.8, label='baseline')
        ax.plot(t, e, color='red', linewidth=.7, alpha=.85, label='ECC')
        ax.set_title(f'{sid} / {pid}   ΔRMS={rms(diff):.3f} mm   FAIL={len(failed)}/{n}', fontsize=10)
        ax.set_xlabel('时间 (s)', fontsize=9)
        ax.set_ylabel('dy (mm)', fontsize=9)
        ax.grid(alpha=.23)
        ax.tick_params(labelsize=9)
        ax.legend(loc='best', fontsize=8, framealpha=.75)
    seg['paired_dy_difference_rms_mm'] = rms(seg_diff)
    seg['paired_count'] = len(seg_diff)
    seg['ecc_fail_count_matches_metrics'] = seg['ecc_fail_count']==metrics['ecc_fail_count']
    report['segments'][sid] = seg
    pos = axes[i-1, 0].get_position()
    fig.text(.008, (pos.y0+pos.y1)/2, f'{sid}\n{metrics["video"]}', fontsize=10, ha='left', va='center', wrap=True)
fig.suptitle('全12段 × M1–M4 原始dy总览 | baseline 绿 / ECC 红\n不滤波、不插值、不删尖刺；失败保留NaN断线；各子图独立纵轴；ΔRMS是方法差异而非精度', fontsize=16)
fig.savefig(png_path, dpi=130)
plt.close(fig)
items = [v for s in report['segments'].values() for v in s['targets'].values()]
report['global_checks'] = {'target_segment_pairs': len(items), 'rows': report['scope']['rows_read'], 'ecc_pass': sum(v['ecc_pass'] for v in items), 'ecc_fail': sum(v['ecc_fail_including_missing'] for v in items), 'fail_by_segment': {k:v['ecc_fail_count'] for k,v in report['segments'].items()}, 'failure_classes': dict(classes_global), 'overlapping_rejected_gates': dict(gates_global), 'baseline_missing': sum(v['baseline_missing'] for v in items), 'all_first_baseline_and_ecc_frame_0_time_0': all(v['first_baseline_valid']['frame_id']==v['first_ecc_valid']['frame_id']==0 and v['first_baseline_valid']['time_s']==v['first_ecc_valid']['time_s']==0 for v in items), 'all_scale_constant_per_target_segment': all(v['scale_constant'] for v in items), 'all_complete_unique_frame_sequences': all(v['complete_unique_frame_sequence'] for v in items), 'all_times_match': all(v['time_matches_frame_over_fps'] for v in items), 'all_failed_ecc_dy_null': all(v['failed_ecc_dy_all_null'] for v in items), 'baseline_cy_formula_max_abs_error_mm': max(v['baseline_cy_formula_max_abs_error_mm'] for v in items), 'baseline_dx_formula_max_abs_error_mm': max(v['baseline_dx_formula_max_abs_error_mm'] for v in items), 'ecc_formula_max_abs_error_mm': max(v['ecc_dy_formula_max_abs_error_mm'] for v in items), 'all_metrics_match': all(all(v['metrics_readonly_comparison'].values()) for v in items), 'paired_dy_difference_rms_mm': rms(all_diff)}
report['segment_08_failure'] = [r for r in report['failure_events'] if r['segment']=='08']
report['limitations'] = ['567/81600为ECC质量门失败的目标帧比例，不是精度错误率；无人工真值。', '05/M4失败563/1200，不能只凭通过子集RMS评估该目标完整表现。', '每段独立重新建立模板，不是旧模板跨机位迁移测试。', '参考anchor存在少数偏离中位数的异常拟合；多半径共享参考帧，spread及残差不证明几何精度。', 'baseline_identity_check.json仅证明01与原有主线指定数据一致，不推广为全部视频精度验证。']
report['overview'] = {'file': png_path.name, 'rows':12, 'columns':4, 'figsize_inches':[24,36], 'dpi':130, 'pixel_size':[3120,4680], 'failed_ecc': 'NaN断线，无滤波无插值无降采样；path.simplify=False', 'replaces_original_plots': False}
after = {str(p.relative_to(OUT)): sha(p) for p in protected}
report['input_integrity'] = {'checked_files':len(before), 'before_sha256':before, 'all_unchanged': before==after, 'changed_files':[k for k in before if before[k]!=after[k]]}
report['audit_issues'] = issues
assert before == after
assert report['global_checks']['rows'] == 81600
assert report['global_checks']['ecc_fail'] == 567
assert not issues
assert report['global_checks']['all_metrics_match']
audit_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
print(json.dumps({'global_checks':report['global_checks'], 'segment_08_failure':report['segment_08_failure'], 'anchor_outliers':report['anchor_outliers_over_1px'], 'inputs_unchanged':before==after}, ensure_ascii=False, indent=2))
