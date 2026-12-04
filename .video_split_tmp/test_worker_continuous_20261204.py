"""隔离验证 worker 连续定位；只向独立 output 子目录写 JSON。"""
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event
import traceback
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from marker_subpixel_tracker import worker
from marker_subpixel_tracker.continuous_localization import ContinuousLocalizer
from marker_subpixel_tracker.tracker import MultiTargetTracker
from utils.common import SENTINEL


class Registry:
    """固定两目标，不参与匹配算法，仅隔离 raw id 到 pid 的映射。"""
    def __init__(self, *args, **kwargs):
        self.targets = {}
        self.initialized = False
        self.loaded_from_disk = False
        self.assign_calls = []

    def ensure_init(self, dets, ts):
        if not self.initialized and dets:
            self.targets = {f'M{d["id"]}': {"box": d["box"]} for d in dets}
            self.initialized = True

    def assign(self, dets, ts):
        self.assign_calls.append([d['id'] for d in dets])
        return {d['id']: f'M{d["id"]}' for d in dets}


def drain(q):
    values = []
    while True:
        try:
            values.append(q.get_nowait())
        except Empty:
            return values


def run_case(name, output_dir, batch_size, short_results=False):
    rng = np.random.default_rng(20261204)
    base = cv2.GaussianBlur(rng.integers(0, 256, (160, 256), dtype=np.uint8), (3, 3), 0)
    boxes = {1: [40, 40, 88, 88], 2: [152, 72, 200, 120]}
    centers = {pid: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
               for pid, b in boxes.items()}
    frames = []
    for fid in range(8):
        shift = fid if fid < 2 else (3 if fid >= 6 else 1)
        gray = cv2.warpAffine(base, np.float32([[1, 0, shift], [0, 1, 0]]), (256, 160))
        if not short_results and fid == 5:
            gray[:] = 0
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        frame[0, 0] = fid
        frames.append(frame)

    class Engine:
        def __init__(self, *args, **kwargs):
            self.warmed = False
            self.calls = []
            engines.append(self)

        def warmup(self):
            self.warmed = True

        def predict(self, batch):
            fids = [int(f[0, 0, 0]) for f in batch]
            self.calls.append(fids)
            if (short_results and fids == [4, 5]) or (not short_results and fids == [4]):
                raise RuntimeError('测试注入：前向批次异常')
            if short_results and fids == [2, 3]:
                return [2]
            return fids

    def track_update(tracker, fid, frame):
        if not short_results and fid == 3:
            raise RuntimeError('测试注入：检测/跟踪异常')
        if (not short_results and fid == 2) or (short_results and fid == 2):
            return []
        shift = fid if fid < 2 else (3 if fid >= 6 else 1)
        return [{'id': pid, 'box': [b[0] + shift, b[1], b[2] + shift, b[3]],
                 'conf': .95} for pid, b in boxes.items()]

    localization_calls = []
    record_calls = []
    engines = []
    sessions = []
    original_record = MultiTargetTracker.record
    original_session_init = worker.MarkerCameraSession.__init__

    def session_init(self, *args, **kwargs):
        original_session_init(self, *args, **kwargs)
        sessions.append(self)

    def spy_record(self, pid, center, box, frame_index):
        record_calls.append({'pid': pid, 'fid': int(frame_index), 'center': list(map(float, center))})
        return original_record(self, pid, center, box, frame_index)

    def localize(frame, box, cfg, prev_center, prev_box, recapture):
        fid = int(frame[0, 0, 0])
        pid = 1 if box[0] < 100 else 2
        localization_calls.append({'fid': fid, 'pid': f'M{pid}',
                                   'previous': None if prev_center is None else prev_center.tolist(),
                                   'recapture': bool(recapture)})
        if fid in (5, 6):
            return None, None, False
        shift = fid if fid < 2 else 3
        center = centers[pid] + [shift, 0]
        if fid == 1:
            center = center + [2, 1]
        return center, np.float64(12), True

    cfg = {'_config_dir': str(ROOT), 'models': {'marker_det': {'weights': 'unused.pt'}},
           'marker': {'localization': {'ecc': {'enabled': True}},
                      'calibration': {'frames': 1, 'min_frames': 1, 'real_diameter_mm': 100}},
           'runtime': {'output_dir': str(output_dir / name), 'display': False,
                       'init': {'persist': False, 'anchor': {'release_after_s': 10}},
                       'batch': {'marker': {'max_frames': batch_size, 'timeout_ms': 10}}}}
    frame_q, result_q, spectrum_q = Queue(), Queue(), Queue()
    for fid, frame in enumerate(frames):
        frame_q.put({'frame_id': fid, 'ts': fid / 30, 'frame': frame})
    frame_q.put(SENTINEL)
    ready = Event()
    with ExitStack() as stack:
        mocks = [
            (worker, 'DetInference', Engine),
            (worker, 'make_byte_tracker', lambda *a, **k: object()),
            (worker, 'tracker_update', track_update),
            (worker, 'MarkerTrackRegistry', Registry),
            (worker, 'select_model_weights', lambda *a: 'unused.pt'),
            (worker.MarkerCameraSession, '__init__', session_init),
            (worker.MarkerCameraSession, 'persist_init', lambda *a: None),
            (worker.MarkerCameraSession, 'finalize_init', lambda *a: None),
            (MultiTargetTracker, 'record', spy_record),
        ]
        for target, attr, value in mocks:
            stack.enter_context(patch.object(target, attr, value))
        stack.enter_context(patch('marker_subpixel_tracker.features.measure_outer_diameter_px',
                                  return_value=(50.0,)))
        stack.enter_context(patch('marker_subpixel_tracker.pipeline.localize_one', side_effect=localize))
        stack.enter_context(patch('viz.render._draw_marker', lambda *a: None))
        worker.run_marker_inference(cfg, [{'id': 'synthetic_cam', 'source': 'synthetic.mp4'}],
                                    {'synthetic_cam': frame_q}, result_q, spectrum_q,
                                    Event(), ready_event=ready)
    results, spectrum = drain(result_q), drain(spectrum_q)
    # 不使用 default=str 或 NaN 清洗，验证生产消息本身可严格序列化。
    json.dumps(results, allow_nan=False)
    json.dumps(spectrum, allow_nan=False)
    assert ready.is_set() and engines[0].warmed
    assert len(sessions) == 1 and isinstance(sessions[0].localizer, ContinuousLocalizer)
    records = [r['data'] for r in results if r['kind'] == 'displacement']
    snapshots = [r['data'] for r in results if r['kind'] == 'frame_snapshot']
    assert len(records) == 16, f'{name}: 应为两目标各8帧，实际{len(records)}'
    indexed = {(r['pid'], r['frame_id']): r for r in records}
    assert len(indexed) == 16
    assert len(snapshots) == 8
    assert {s['frame_id'] for s in snapshots} == set(range(8))
    assert all(s['pids'] == ['M1', 'M2'] for s in snapshots)
    hold_fids = (2, 3, 4, 5) if not short_results else (2, 3, 4, 5)
    for pid in ('M1', 'M2'):
        assert indexed[pid, 0]['source'] == 'baseline_initial'
        assert indexed[pid, 1]['source'].startswith('ecc_')
        assert indexed[pid, 1]['measurement_valid']
        assert abs(indexed[pid, 1]['cx'] - (centers[int(pid[1:])][0] + 1)) < .15
        for held_count, fid in enumerate(hold_fids, 1):
            row, previous = indexed[pid, fid], indexed[pid, fid - 1]
            assert row['source'] == 'hold' and row['quality'] == 'held'
            assert row['measurement_valid'] is False and row['continuous'] is False
            assert row['held_frames'] == held_count
            for key in ('cx', 'cy', 'cum_dx_px', 'cum_dy_px', 'cum_dx_mm', 'cum_dy_mm'):
                assert np.isfinite(row[key]) and row[key] == previous[key], (name, pid, fid, key)
        recovered = indexed[pid, 6]
        assert recovered['source'].startswith('ecc_') and recovered['measurement_valid']
        assert recovered['held_frames'] == 0 and recovered['dx_px'] is None
        assert abs(recovered['cum_dx_px'] - 3) < .15
        assert recovered['reference_frame_id'] == 0
        calls = [c for c in record_calls if c['pid'] == pid]
        assert [c['fid'] for c in calls] == [0, 1, 7], calls
        at_recovery = next(c for c in localization_calls if c['pid'] == pid and c['fid'] == 6)
        assert at_recovery['previous'] == calls[1]['center']
        assert at_recovery['recapture'] is True
        assert calls[1]['center'][0] != indexed[pid, 1]['cx']
    samples = [s for s in spectrum if s is not SENTINEL and 'pid' in s]
    assert len(samples) == len(records)
    for sample, record in zip(samples, records):
        for key in ('pid', 'frame_id', 'source', 'quality', 'measurement_valid', 'continuous',
                    'held_frames', 'cum_dx_mm', 'cum_dy_mm', 'cum_dx_px', 'cum_dy_px'):
            assert sample[key] == record[key], (name, key)
        for axis in ('dx', 'dy'):
            assert sample[f'{axis}_mm'] == record[f'cum_{axis}_mm']
            assert sample[f'{axis}_px'] == record[f'cum_{axis}_px']
    assert results[-1]['kind'] == 'camera_inference_done'
    assert sum(r['kind'] == 'camera_inference_done' for r in results) == 1
    assert spectrum[-1] is SENTINEL
    assert spectrum[-2]['kind'] == 'camera_done'
    assert sum(s is not SENTINEL and s.get('kind') == 'camera_done' for s in spectrum) == 1
    assert all(not item for item in sessions[0].registry.assign_calls[2:5])
    return {'name': name, 'passed': True, 'predict_batches': engines[0].calls,
            'baseline_record_calls': record_calls, 'baseline_localize_calls': localization_calls,
            'result_messages': results, 'spectrum_messages': spectrum}


def main():
    parent = ROOT / 'output'
    assert parent.is_dir()
    output = parent / ('worker_continuous_validation_20261204_' + datetime.now().strftime('%H%M%S_%f'))
    output.mkdir(exist_ok=False)
    report = {'passed': False, 'cases': []}
    try:
        report['cases'].append(run_case('异常与恢复', output, 1))
        report['cases'].append(run_case('结果不足与整批异常', output, 2, short_results=True))
        report['passed'] = True
    except Exception:
        report['error'] = traceback.format_exc()
        raise
    finally:
        path = output / 'validation.json'
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print(f'验证报告: {path}')
    print('通过：2个场景，32条位移记录，真实ContinuousLocalizer，baseline隔离与EOF验证。')


if __name__ == '__main__':
    main()
