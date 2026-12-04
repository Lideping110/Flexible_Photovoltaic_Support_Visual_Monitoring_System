"""固定模板持久化独立回归；仅使用新 output。"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from marker_subpixel_tracker.continuous_localization import ContinuousLocalizer
from utils.supervisor import clear_run_outputs


def snapshot(folder):
    return {p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in folder.iterdir() if p.is_file()}


def rejected(folder):
    try:
        ContinuousLocalizer().attach_init(folder, 'cam')
    except RuntimeError as exc:
        assert '--refresh-init' in str(exc)
        return
    raise AssertionError(f'未拒绝残包: {folder}')


def main():
    # 非自逆排列可区分 lap 的 row->col 与 col->row，防止重启目标漏绑。
    from marker_subpixel_tracker.identity import MarkerTrackRegistry
    registry = MarkerTrackRegistry('cam')
    targets = [{'pid': f'M{i+1}', 'box': [i*400, 20, i*400+30, 50]} for i in range(4)]
    registry.load_targets(targets, 0)
    order = [3, 0, 1, 2]
    dets = [{'id': j+10, 'box': targets[i]['box']} for j, i in enumerate(order)]
    assert registry.assign(dets, 0) == {j+10: f'M{i+1}' for j, i in enumerate(order)}
    out = ROOT / 'output' / ('fixed_persistence_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder = out / 'marker/cam/init'
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(42)
    gray = cv2.GaussianBlur(rng.integers(0, 256, (160, 160), dtype=np.uint8), (3, 3), 0)
    a = ContinuousLocalizer()
    a.attach_init(folder, 'cam')
    box = [40, 40, 88, 88]
    for pid, fid in [('M1', 500), ('M2', 502)]:
        r = a.resolve(pid, gray, box, [64, 64], True, fid, 1)
        assert r['source'] == 'baseline_initial'
        assert (folder / f'ecc_fixed_{pid}.npy').is_file()
        assert np.array_equal(np.load(folder / f'ecc_fixed_{pid}.npy', allow_pickle=False), a.states[pid]['fixed']['template'])
        preview = cv2.imdecode(np.fromfile(folder / f'ecc_fixed_{pid}.png', dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        assert preview is not None and np.array_equal(preview, np.rint(a.states[pid]['fixed']['template'] * 255).astype(np.uint8))
    # 模板先于身份状态落盘，崩溃时必须拒绝。
    rejected(folder)
    (folder / 'init_state.json').write_text(json.dumps({'cam_id': 'cam', 'branch': 'marker', 'targets': [{'pid': 'M1'}, {'pid': 'M2'}, {'pid': 'M3'}]}), encoding='utf-8')
    original = snapshot(folder)
    for _ in range(2):
        b = ContinuousLocalizer()
        b.attach_init(folder, 'cam')
        for pid in ('M1', 'M2'):
            assert np.array_equal(a.states[pid]['fixed']['template'], b.states[pid]['fixed']['template'])
            assert b.states[pid]['short'] is None and b.last(pid) is None
            assert b.states[pid]['max_frame_id'] is None
            with patch.object(b, '_reference', side_effect=ValueError('禁止采新参考')):
                r = b.resolve(pid, gray, box, [66, 65], True, 0, 9)
            assert r['source'] == 'ecc_fixed' and r['measurement_valid']
            assert np.linalg.norm(r['center'] - [64, 64]) < .1
            assert b.states[pid]['max_frame_id'] == 0
            assert r['reference_frame_id'] in (500, 502)
        for pid in ('M3', 'M4'):
            try:
                b.resolve(pid, gray, box, [64, 64], True, 1, 1)
                raise AssertionError('允许重启补建 pid')
            except RuntimeError as exc:
                assert '--refresh-init' in str(exc)
        assert original == snapshot(folder)
    cases = []
    for name in ('缺npy', '坏hash', '坏尺寸', '坏dtype', '非有限', '坏坐标', '坏帧号', '临时文件', '旧包', '缺状态', '坏json'):
        dest = out / name
        shutil.copytree(folder, dest)
        manifest = json.loads((dest / 'ecc_fixed.json').read_text(encoding='utf-8'))
        npy = dest / 'ecc_fixed_M1.npy'
        if name == '缺npy':
            npy.unlink()
        elif name == '坏hash':
            npy.write_bytes(b'corrupt')
        elif name in ('坏尺寸', '坏dtype', '非有限'):
            arr = np.ones((24, 25), np.float32) if name == '坏尺寸' else np.load(npy, allow_pickle=False)
            if name == '坏dtype':
                arr = arr.astype(np.float64)
            if name == '非有限':
                arr[0, 0] = np.nan
            np.save(npy, arr, allow_pickle=False)
            manifest['targets']['M1']['sha256'] = hashlib.sha256(npy.read_bytes()).hexdigest()
        elif name == '坏坐标':
            manifest['targets']['M1']['reference']['center'] = [-1, 64]
        elif name == '坏帧号':
            manifest['targets']['M1']['reference']['frame_id'] = -1
        elif name == '临时文件':
            (dest / 'ecc_fixed_M9.npy.tmp').write_bytes(b'partial')
        elif name == '旧包':
            for p in dest.glob('ecc_fixed*'):
                p.unlink()
        elif name == '缺状态':
            (dest / 'init_state.json').unlink()
        if name not in ('旧包',):
            (dest / 'ecc_fixed.json').write_text('{' if name == '坏json' else json.dumps(manifest), encoding='utf-8')
        rejected(dest)
        disabled = ContinuousLocalizer({'enabled': False})
        disabled.attach_init(dest, 'cam')
        assert disabled.resolve('M1', gray, box, [64, 64], True, 0, 1)['source'] == 'baseline_compatibility'
        cases.append(name)
    cfg = {'runtime': {'output_dir': str(out)}, 'cameras': [{'id': 'cam', 'task': 'marker'}]}
    (folder / 'ecc_fixed_M9.npy.tmp').write_bytes(b'partial')
    (folder / 'ecc_fixed.json.tmp').write_bytes(b'partial')
    (folder / 'user.txt').write_text('保留', encoding='utf-8')
    before = snapshot(folder)
    clear_run_outputs(cfg, False)
    assert before == snapshot(folder)
    clear_run_outputs(cfg, True)
    assert {p.name for p in folder.iterdir()} == {'user.txt'}
    fresh = ContinuousLocalizer()
    fresh.attach_init(folder, 'cam')
    fresh.resolve('M1', gray, box, [65, 64], True, 0, 1)
    assert not np.array_equal(fresh.states['M1']['fixed']['template'], a.states['M1']['fixed']['template'])
    report = {'passed': True, 'corruption_cases': cases, 'restored_objects': 2, 'hash_mtime_unchanged': True, 'refresh_rebuilt': True, 'disabled_compatible': True}
    (out / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(out)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
