"""Two-marker planar approximate distance, using the production inference worker.
Run from repository root with .venv/Scripts/python.exe measure_marker_distance.py --help.
Each invocation creates fresh tracking/calibration in an isolated output directory.
"""
import argparse
from contextlib import contextmanager
import sys
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np
from utils.config import load_config
from utils.common import SENTINEL, open_camera
from marker_subpixel_tracker.worker import run_marker_inference

ROOT = Path(__file__).resolve().parent


@contextmanager
def capture_native_stderr(path):
    """Capture native OpenCV/FFmpeg diagnostics as well as Python stderr.

    Process-wide redirection is limited to this standalone entry point.
    Raw diagnostics may contain source addresses; do not publish this file.
    """
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with path.open('ab', buffering=0) as sink:
            os.dup2(sink.fileno(), 2)
            try:
                yield
            finally:
                sys.stderr.flush()
                os.dup2(saved, 2)
    finally:
        os.close(saved)


def measure_pair(records, pids, diameter_mm=100.):
    result = dict(valid=False, reason='missing_marker', pids=list(pids))
    pair = [records.get(pid) for pid in pids]
    if any(r is None for r in pair):
        return result
    if any(not r.get('measurement_valid') or not r.get('continuous') or
           r.get('source') == 'hold' for r in pair):
        result['reason'] = 'invalid_or_held_center'
        return result
    if pair[0]['frame_id'] != pair[1]['frame_id']:
        result['reason'] = 'different_frames'
        return result
    keys = ('cx', 'cy', 'mm_per_px')
    if any(r.get(k) is None or not math.isfinite(float(r[k])) for r in pair for k in keys):
        result['reason'] = 'calibration_or_center_unavailable'
        return result
    scales = [float(r['mm_per_px']) for r in pair]
    if min(scales) <= 0:
        result['reason'] = 'invalid_scale'
        return result
    # Equal-depth, fronto-parallel approximation only; never scale absolute pixel
    # coordinates independently with two different scales and subtract them.
    scale = sum(scales)/2
    mismatch = abs(scales[0]-scales[1])/scale
    dx = float(pair[1]['cx']-pair[0]['cx'])
    dy = float(pair[1]['cy']-pair[0]['cy'])
    result.update(centers_px=[[r['cx'], r['cy']] for r in pair],
                  diameter_px=[diameter_mm/s for s in scales], mm_per_px=scales,
                  common_mm_per_px=scale, scale_relative_difference=mismatch,
                  dx_px=dx, dy_px=dy,
                  approximate_dx_mm=dx*scale, approximate_dy_mm=dy*scale,
                  basis='same_depth_frontoparallel_image_axes_approximation')
    result.update(valid=True, reason='approximate_planar_distance', dx_mm=dx*scale,
                  dy_mm=dy*scale, horizontal_mm=abs(dx*scale),
                  vertical_mm=abs(dy*scale), planar_mm=math.hypot(dx, dy)*scale)
    return result


def draw_distance_overlay(frame, records, result):
    """Image-axis right triangle: A -> (Bx, Ay) -> B, with signed mm labels."""
    image = frame.copy()
    height, width = image.shape[:2]

    def label(text, point, color=(0, 255, 255)):
        size, baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
        x = max(4, min(int(point[0]), width-size[0]-6))
        y = max(size[1]+5, min(int(point[1]), height-baseline-5))
        cv2.rectangle(image, (x-3, y-size[1]-3), (x+size[0]+3, y+baseline+3), (20, 20, 20), -1)
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2, cv2.LINE_AA)

    for pid, row in records.items():
        if row.get('cx') is None or row.get('cy') is None:
            continue
        point = (round(row['cx']), round(row['cy']))
        cv2.drawMarker(image, point, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        label(pid, (point[0]+10, point[1]-10))
    centers = result.get('centers_px')
    dx = result.get('dx_mm', result.get('approximate_dx_mm'))
    dy = result.get('dy_mm', result.get('approximate_dy_mm'))
    if centers is not None and dx is not None and dy is not None:
        a, b = [tuple(round(v) for v in point) for point in centers]
        corner = (b[0], a[1])
        cv2.line(image, a, b, (190, 190, 190), 2, cv2.LINE_AA)
        cv2.line(image, a, corner, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.line(image, corner, b, (255, 200, 0), 2, cv2.LINE_AA)
        if abs(b[0]-a[0]) > 16 and abs(b[1]-a[1]) > 16:
            sx = 1 if a[0] > corner[0] else -1
            sy = 1 if b[1] > corner[1] else -1
            cv2.polylines(image, [np.array([
                [corner[0]+sx*8, corner[1]], [corner[0]+sx*8, corner[1]+sy*8],
                [corner[0], corner[1]+sy*8]], dtype='int32')], False, (255, 255, 255), 1)
        prefix = '' if result['valid'] else '~'
        label(f'dx={prefix}{dx:+.2f} mm', ((a[0]+corner[0])/2-65, a[1]+28))
        label(f'dy={prefix}{dy:+.2f} mm', (corner[0]+15, (corner[1]+b[1])/2), (255, 200, 0))
        label(f'dx={prefix}{dx:+.2f} mm   dy={prefix}{dy:+.2f} mm', (16, 30))
        mismatch = result['scale_relative_difference']*100
        label(f'Scale difference: {mismatch:.2f}% | '+('PASS (approximate)' if result['valid'] else 'UNVALIDATED: '+result['reason']),
              (16, 62), (0, 255, 255) if result['valid'] else (0, 120, 255))
        label('Diameter(px): '+str([round(v, 2) for v in result['diameter_px']]), (16, 94))
    else:
        label('INVALID: '+result.get('reason', 'unavailable'), (16, 30), (0, 120, 255))
    return image


class LiveCapture:
    """Lazy-start reader: first get occurs only after production model warmup."""
    def __init__(self, source, stop, out):
        self.source, self.stop, self.out = source, stop, out
        self.frames = queue.Queue(maxsize=2)
        self.thread = None
        self.cap = None
        self.fps = None
        self.epoch = 0
        self.error = None
        self.log_lock = threading.Lock()
        self.dropped_frames = 0
        self.open_attempts = 0
        self.read_failures = 0
        self.captured_frames = 0
        self.last_drop_log = 0.

    def log(self, event, **fields):
        row = dict(event=event, monotonic_s=time.monotonic(), **fields)
        with self.log_lock:
            with (self.out/'capture.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False)+'\n')
        print('[capture]', event, fields, flush=True)

    def _run(self):
        sequence = 0
        started = time.monotonic()
        try:
            while not self.stop.is_set():
                self.epoch += 1
                self.open_attempts += 1
                self.log('connecting', epoch=self.epoch, attempt=self.open_attempts)
                open_started = time.monotonic()
                self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE,
                    cv2.CAP_PROP_N_THREADS, 1,
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
                if not self.cap.isOpened():
                    self.log('open_failed', epoch=self.epoch,
                             open_seconds=time.monotonic()-open_started)
                    self.cap.release()
                    self.stop.wait(1.)
                    continue
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                self.fps = fps if math.isfinite(fps) and fps > 0 else None
                self.log('connected', epoch=self.epoch, source_fps=self.fps,
                         open_seconds=time.monotonic()-open_started)
                failures = 0
                while not self.stop.is_set():
                    t0 = time.monotonic()
                    ok, frame = self.cap.read()
                    elapsed = time.monotonic()-t0
                    if not ok or frame is None:
                        failures += 1
                        self.read_failures += 1
                        self.log('read_failed', epoch=self.epoch,
                                 consecutive_failures=failures, read_seconds=elapsed)
                        if failures >= 3:
                            self.log('reconnecting', epoch=self.epoch)
                            break
                        self.stop.wait(.1)
                        continue
                    if failures:
                        # Even a transient decoding failure interrupts continuity.
                        self.epoch += 1
                        self.log('read_recovered', epoch=self.epoch)
                    failures = 0
                    sequence += 1
                    self.captured_frames = sequence
                    item = dict(frame=frame, capture_sequence=sequence,
                                capture_epoch=self.epoch, ts=time.monotonic()-started,
                                source_fps=self.fps, time_basis='capture_monotonic_arrival',
                                arrival_t=time.monotonic())
                    if self.frames.full():
                        try:
                            dropped = self.frames.get_nowait()
                            self.dropped_frames += 1
                            if time.monotonic()-self.last_drop_log >= 1.:
                                self.log('queue_frame_dropped',
                                         dropped_capture_sequence=dropped['capture_sequence'],
                                         dropped_total=self.dropped_frames)
                                self.last_drop_log = time.monotonic()
                        except queue.Empty:
                            pass
                    self.frames.put_nowait(item)
                self.cap.release()
                self.stop.wait(.2)
        except Exception as exc:
            self.error = type(exc).__name__
            self.log('reader_error', error_type=self.error)
        finally:
            if self.cap is not None:
                self.cap.release()

    def read_message(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, name='distance-capture', daemon=True)
            self.thread.start()
        while not self.stop.is_set():
            try:
                return self.frames.get(timeout=.5)
            except queue.Empty:
                if not self.thread.is_alive():
                    raise RuntimeError('Capture thread stopped: '+str(self.error))
        return None

    def release(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=15.)
            if self.thread.is_alive():
                self.log('shutdown_timeout')


class Monitor:
    """Synchronous frame queue/result sink: production worker stays unchanged."""
    def __init__(self, cap, fps, out, args, stop):
        self.cap, self.fps, self.out, self.args, self.stop = cap, fps, out, args, stop
        self.frame = None
        self.index = -1
        self.records = {}
        self.pids = tuple(args.pids) if args.pids else None
        self.last_print = 0.
        self.file = (out/'distances.jsonl').open('x', encoding='utf-8')
        self.raw = (out/'tracking.jsonl').open('x', encoding='utf-8')
        self.total = self.valid = 0
        self.previous_capture = None
        self.current_ts = 0.
        self.capture_info = {}

    def put(self, message, timeout=None):
        if message.get('kind') == 'displacement':
            row = message['data']
            self.records[row['pid']] = row
            self.raw.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')

    def flush(self):
        if self.frame is None:
            return
        if self.pids is None:
            good = [r for r in self.records.values() if r.get('measurement_valid') and r.get('continuous')]
            if len(good) == 2:
                self.pids = tuple(r['pid'] for r in sorted(good, key=lambda r:r['cx']))
            # More than two markers requires explicit --pids; never silently choose.
        result = (measure_pair(self.records, self.pids, 100.)
                  if self.pids else dict(valid=False, reason='specify_pids_if_not_exactly_two_markers'))
        result.update(frame_id=self.index, t_s=self.current_ts,
                      distance_label=self.args.label, **self.capture_info)
        self.file.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
        self.file.flush()
        self.total += 1
        self.valid += int(result['valid'])
        if time.monotonic()-self.last_print >= self.args.print_interval:
            print(json.dumps(result, ensure_ascii=False), flush=True)
            self.last_print = time.monotonic()
        image = draw_distance_overlay(self.frame, self.records, result)
        # One lossless annotated image per frame; numbering starts at 1.
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise IOError(f'Cannot encode distance frame {self.index}')
        encoded.tofile(str(self.out/f'{self.index+1}.png'))
        if self.args.show:
            cv2.imshow('Two marker distance - approximate mm', image)
            if cv2.waitKey(1) & 255 in (27, ord('q')):
                self.stop.set()
        self.frame = None
        self.records = {}

    def get(self, timeout=None):
        self.flush()
        if self.stop.is_set() or (self.args.max_frames and self.index+1 >= self.args.max_frames):
            return SENTINEL
        if isinstance(self.cap, LiveCapture):
            item = self.cap.read_message()
            if item is None:
                return SENTINEL
            previous = self.previous_capture
            reset_session = previous is not None and item['capture_epoch'] != previous[1]
            discontinuity = previous is not None and (
                reset_session or item['capture_sequence'] != previous[0]+1)
            self.previous_capture = (item['capture_sequence'], item['capture_epoch'])
            if discontinuity:
                self.cap.log('tracking_discontinuity', reset_session=reset_session,
                             capture_sequence=item['capture_sequence'])
            if reset_session and not self.args.pids:
                self.pids = None
            self.capture_info = {k:item[k] for k in ('capture_sequence', 'capture_epoch')}
            self.capture_info['tracking_discontinuity'] = discontinuity
            item.update(reset_session=reset_session, tracking_discontinuity=discontinuity)
        else:
            ok, frame = self.cap.read()
            if not ok:
                return SENTINEL
            item = dict(frame=frame, ts=(self.index+1)/self.fps,
                        source_fps=self.fps, time_basis='source_frame_clock_cfr_assumed')
        self.index += 1
        self.frame = item['frame']
        self.current_ts = item['ts']
        item['frame_id'] = self.index
        return item


def main():
    parser = argparse.ArgumentParser(description='主线检测+亚像素/ECC跟踪，两靶标同平面近似测距')
    parser.add_argument('--config', default=str(ROOT/'config.yaml'))
    parser.add_argument('--source', help='视频路径、RTSP或摄像头编号；缺省取配置marker_cam_01')
    parser.add_argument('--pids', nargs=2, help='例如M1 M2；画面恰有两个目标时自动按初次左右位置锁定')
    parser.add_argument('--show', action='store_true', help='显示画面，Q或Esc退出')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--label', default='', help='测试距离标签，例如5m；不是自动测得的相机距离')
    parser.add_argument('--print-interval', type=float, default=1.)
    args = parser.parse_args()
    if args.max_frames < 0 or args.print_interval < 0:
        parser.error('invalid frame count/print interval')
    cfg = load_config(args.config)
    camera = dict(next(c for c in cfg['cameras'] if c.get('task') == 'marker'))
    source = args.source or camera['url']
    if not str(source).isdigit() and '://' not in str(source):
        source = str((ROOT/str(source)).resolve())
    network_rtsp = str(source).lower().startswith(('rtsp://', 'rtsps://'))
    if network_rtsp:
        # Prefer complete decoded frames over aggressive startup/latency flags.
        os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = (
            'rtsp_transport;tcp|err_detect;explode')
    stop = threading.Event()
    cap = None
    fps = None
    if not network_rtsp:
        cap = open_camera(int(source) if str(source).isdigit() else source, low_latency=False)
        if cap is None or not cap.isOpened():
            raise RuntimeError('Cannot open video source')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise RuntimeError('Source FPS unavailable')
    out = ROOT/'output'/('marker_distance_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    cfg['runtime']['output_dir'] = str(out)
    cfg['runtime']['display'] = False
    cfg['runtime']['batch']['marker']['max_frames'] = 1
    cfg['marker']['calibration']['real_diameter_mm'] = 100.
    cfg['marker']['calibration']['min_frames'] = 8
    cfg['marker']['calibration']['frames'] = 16
    cfg['marker']['calibration']['save_debug'] = True
    camera.update(url=source, enabled=True)
    if network_rtsp:
        cap = LiveCapture(source, stop, out)
    monitor = Monitor(cap, fps, out, args, stop)
    print('OUTPUT', out, flush=True)
    try:
        with capture_native_stderr(out/'decoder_stderr.log'):
            try:
                run_marker_inference(cfg, [camera], {camera['id']: monitor}, monitor,
                                     None, stop, refresh_init=True)
            except KeyboardInterrupt:
                stop.set()
            finally:
                # Stop acquisition even if final image encoding/flush raises.
                stop.set()
                try:
                    monitor.flush()
                finally:
                    cap.release()
    finally:
        monitor.file.close()
        monitor.raw.close()
        if args.show:
            cv2.destroyAllWindows()
        # Explicit user policy: discard only this run's final annotated image.
        # This is not an automatic corruption detector; keep all numeric records.
        removed_final_image = None
        if monitor.total:
            final_image = out/f'{monitor.index+1}.png'
            if final_image.is_file():
                final_image.unlink()
                removed_final_image = final_image.name
        summary = dict(frames=monitor.total, valid_frames=monitor.valid,
                       saved_distance_images=monitor.total-int(removed_final_image is not None),
                       removed_final_image=removed_final_image,
                       image_numbering='1-based; N.png corresponds to frame_id N-1',
                       diameter_mm=100., pids=monitor.pids, label=args.label,
                       scale_difference_gate_enabled=False,
                       note='Approximate image-axis planar distance; no perspective/distortion correction. Restart after camera/target depth changes.')
        if isinstance(cap, LiveCapture):
            summary['capture'] = dict(captured_frames=cap.captured_frames,
                                      queue_dropped_frames=cap.dropped_frames,
                                      open_attempts=cap.open_attempts,
                                      read_failures=cap.read_failures,
                                      reader_error=cap.error)
        (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
