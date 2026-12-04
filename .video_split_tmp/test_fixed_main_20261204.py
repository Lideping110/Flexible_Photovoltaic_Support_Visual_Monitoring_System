"""真实 main 两次运行，独立生成30秒视频与 output，不操作旧产物。"""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import yaml


def snapshot(folder):
    return {p.name: {'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'mtime_ns': p.stat().st_mtime_ns}
            for p in folder.iterdir() if p.is_file()}


def main():
    out = ROOT / 'output' / ('fixed_main_30s_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    source = sorted((ROOT / 'babiao/1202').glob('*.mp4'))[0]
    cap = cv2.VideoCapture(str(source))
    assert cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    video = out / 'input_30s.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    assert writer.isOpened()
    count = 0
    while count < round(fps * 30):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        count += 1
    cap.release()
    writer.release()
    assert count == round(fps * 30)
    cfg = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
    cfg['cameras'] = [dict(next(c for c in cfg['cameras'] if c['task'] == 'marker'), enabled=True, url=str(video))]
    cam = cfg['cameras'][0]['id']
    for model in cfg['models'].values():
        if 'weights' in model:
            model['weights'] = str((ROOT / model['weights']).resolve())
    cfg['runtime']['output_dir'] = str(out / 'main_output')
    cfg['runtime']['display'] = False
    cp = out / 'config.yaml'
    cp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    report = {'source': str(source), 'frames': count, 'fps': fps, 'runs': [], 'passed': False}
    folder = out / 'main_output/marker' / cam / 'init'
    previous = None
    print(f'OUTPUT {out}', flush=True)
    try:
        for index in (1, 2):
            cmd = [str(ROOT / '.venv/Scripts/python.exe'), '-B', str(ROOT / 'main.py'), '--config', str(cp), '--no-dashboard']
            if index == 1:
                cmd.append('--refresh-init')
            with (out / f'main_{index}.log').open('w', encoding='utf-8') as stream:
                result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
            assert result.returncode == 0, f'main_{index} 退出异常'
            current = snapshot(folder)
            assert 'ecc_fixed.json' in current
            rows_path = folder.parent / 'displacement.jsonl'
            rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            assert (folder.parent / '.rec_done').is_file()
            expected = {(fid, pid) for fid in range(count) for pid in ('M1', 'M2', 'M3', 'M4')}
            actual = {(r['frame_id'], r['pid']) for r in rows}
            assert len(rows) == count * 4 and actual == expected, '重启必须保留每帧全部四目标，不能仅验证模板不变'
            assert all(isinstance(r.get('cum_dy_mm'), (int, float)) and __import__('math').isfinite(r['cum_dy_mm']) for r in rows)
            if previous is not None:
                assert current == previous, '普通重启修改了初始化文件'
                first = [r for r in rows if r['frame_id'] == 0]
                assert first and all(r['source'] != 'baseline_initial' for r in first)
            report['runs'].append({'index': index, 'returncode': result.returncode, 'files': current, 'rows': len(rows), 'first_frame_sources': [r['source'] for r in rows if r['frame_id'] == 0]})
            previous = current
            print(f'PASS main_{index}, rows={len(rows)}', flush=True)
        report['passed'] = True
    finally:
        (out / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'PASS {out / "validation.json"}', flush=True)


if __name__ == '__main__':
    main()
