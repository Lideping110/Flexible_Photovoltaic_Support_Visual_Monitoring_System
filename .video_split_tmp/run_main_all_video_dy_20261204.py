"""Run real main independently for all 12 videos; plot only actual cumulative dy."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from datetime import datetime
from collections import Counter
import cv2
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / '.venv/Scripts/python.exe'

def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def plot(out, items, filename='all_videos_dy_overview.png'):
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False, 'path.simplify': False})
    fig, axes = plt.subplots(len(items), 4, figsize=(25, max(5, 2.85 * len(items) + 1.5)), dpi=150, squeeze=False)
    for i, item in enumerate(items):
        for j, pid in enumerate(['M1', 'M2', 'M3', 'M4']):
            ax = axes[i, j]
            rows = sorted((r for r in item['_rows'] if r['pid'] == pid), key=lambda r: r['frame_id'])
            t = [r['ts'] for r in rows]
            y = [r['cum_dy_mm'] for r in rows]
            ax.plot(t, y, color='#c83336', lw=0.65)
            for quality, color, marker in [('degraded', '#d08800', 'x'), ('held', '#744bb0', 's')]:
                selected = [r for r in rows if r.get('quality') == quality]
                ax.scatter([r['ts'] for r in selected], [r['cum_dy_mm'] for r in selected], c=color, marker=marker, s=17, zorder=4)
            ax.set_title(f"{item['video']} | {pid}", fontsize=9)
            ax.set_ylabel('累计 dy (mm)', fontsize=8)
            ax.set_xlabel('视频相对时间 (s)', fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.23)
            ax.axhline(0, color='#999999', lw=0.4)
    fig.suptitle(f'全部{len(items)}段视频 · 当前 main.py 真实主线重跑 · 累计 dy 时移曲线\n原始逐帧输出，不滤波、不插值；每段以各目标初始化位置为零点', fontsize=17, y=0.995)
    fig.legend(handles=[Line2D([0], [0], color='#c83336', label='主线累计 dy（含明确标记的补位数值）'), Line2D([0], [0], marker='x', color='#d08800', linestyle='None', label='降级测量'), Line2D([0], [0], marker='s', color='#744bb0', linestyle='None', label='保持上次输出')], loc='upper center', bbox_to_anchor=(0.5, 0.979), ncol=3, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.963), h_pad=1.6)
    fig.savefig(out / filename, facecolor='white')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', default=str(ROOT / 'babiao/1202'))
    args = parser.parse_args()
    input_dir = Path(args.input_dir).resolve()
    videos = sorted(p for p in input_dir.rglob('*') if p.is_file() and p.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.m4v', '.ts'})
    assert videos, f'没有视频: {input_dir}'
    out = ROOT / 'output' / ('main_all_video_dy_' + input_dir.name + '_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    print('OUTPUT', out, flush=True)
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
    protected = [ROOT / 'config.yaml', ROOT / 'main.py', ROOT / 'dashboard.py', *sorted((ROOT / 'marker_subpixel_tracker').glob('*.py')), *videos]
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    save(out / 'input_hashes_before.json', before)
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    items = []
    for number, video in enumerate(videos, 1):
        relative = video.relative_to(input_dir)
        print(f'BEGIN {number}/{len(videos)} {relative.as_posix()}', flush=True)
        target = out / relative.with_suffix('')
        target.mkdir(parents=True, exist_ok=False)
        config = copy.deepcopy(cfg)
        for cam in config['cameras']:
            cam['enabled'] = cam['id'] == 'marker_cam_01'
            if cam['enabled']:
                cam['url'] = str(video.resolve())
        config['runtime']['output_dir'] = str((target / 'main_output').resolve())
        config['runtime']['display'] = False
        cp = target / 'config.yaml'
        cp.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
        cap = cv2.VideoCapture(str(video))
        assert cap.isOpened(), str(video)
        count, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        cmd = [str(PYTHON), '-B', str(ROOT / 'main.py'), '--config', str(cp), '--refresh-init', '--no-dashboard']
        provenance = {'video': video.name, 'command': cmd, 'source_frame_count': count, 'source_fps': fps, 'baseline_reused': False, 'started_at': datetime.now().astimezone().isoformat()}
        save(target / 'run_metadata.json', provenance)
        with (target / 'main.log').open('w', encoding='utf-8') as log:
            code = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        provenance.update(returncode=code, finished_at=datetime.now().astimezone().isoformat())
        save(target / 'run_metadata.json', provenance)
        assert code == 0, f'{video.name}: main exit {code}'
        camera = target / 'main_output/marker/marker_cam_01'
        assert (camera / '.rec_done').is_file(), 'missing recorder completion'
        rows = [json.loads(line) for line in (camera / 'displacement.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        keys = [(r['frame_id'], r['pid']) for r in rows]
        assert len(set(keys)) == len(keys), 'duplicate target/frame'
        expected = {(fid, pid) for fid in range(count) for pid in ['M1', 'M2', 'M3', 'M4']}
        missing, extra = expected - set(keys), set(keys) - expected
        nonfinite = [(r['frame_id'], r['pid']) for r in rows if not isinstance(r.get('cum_dy_mm'), (int, float)) or not math.isfinite(r['cum_dy_mm'])]
        item = {'video': relative.as_posix(), 'folder': relative.with_suffix('').as_posix(), 'source_frames': count, 'fps': fps, 'displacement_rows': len(rows), 'missing_count': len(missing), 'extra_count': len(extra), 'nonfinite_count': len(nonfinite), 'source_counts': dict(Counter(r.get('source') for r in rows)), 'quality_counts': dict(Counter(r.get('quality') for r in rows)), 'passed': not missing and not extra and not nonfinite}
        save(target / 'validation.json', {**item, 'missing': sorted(missing), 'extra': sorted(extra), 'nonfinite': nonfinite})
        if not item['passed']:
            print(f'QUALITY_WARNING {relative}: missing={len(missing)} extra={len(extra)} nonfinite={len(nonfinite)}; 记录异常并继续全部视频', flush=True)
        items.append({**item, '_rows': rows})
        save(out / 'summary.json', {'status': 'running', 'videos': [{k:v for k,v in x.items() if k != '_rows'} for x in items]})
        print(f'DONE {number}/{len(videos)} rows={len(rows)} sources={item["source_counts"]}', flush=True)
    after = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    save(out / 'input_hashes_after.json', after)
    assert before == after, 'protected source or config modified'
    plot(out, items)
    for group in sorted({Path(x['folder']).parts[0] for x in items if len(Path(x['folder']).parts) > 1}):
        plot(out, [x for x in items if Path(x['folder']).parts[0] == group], f'{group}_dy_overview.png')
    image = cv2.imread(str(out / 'all_videos_dy_overview.png'))
    assert image is not None and image.shape[0] > 1000
    summary = {'status': 'PASS' if all(x['passed'] for x in items) else 'COMPLETED_WITH_DATA_WARNINGS', 'finished_at': datetime.now().astimezone().isoformat(), 'real_main_runs': len(items), 'source_frames': sum(x['source_frames'] for x in items), 'displacement_rows': sum(x['displacement_rows'] for x in items), 'source_counts': dict(sum((Counter(x['source_counts']) for x in items), Counter())), 'quality_counts': dict(sum((Counter(x['quality_counts']) for x in items), Counter())), 'protected_unchanged': before == after, 'image': 'all_videos_dy_overview.png', 'image_size': [image.shape[1], image.shape[0]], 'videos': [{k:v for k,v in x.items() if k != '_rows'} for x in items]}
    save(out / 'summary.json', summary)
    print('FINAL', json.dumps(summary, ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
