"""拉流进程：每个分支一个进程，内部每摄像头一个读流线程。

- pole 分支：线程内按 sample_fps 抽帧（grab+retrieve 保时序），
  并按 cameras[].undistort 逐相机决定是否用本摄像头 K/dist 去畸变。
- marker 分支：逐帧解码（sample_fps=None）。
- 帧消息 {"cam_id","frame_id","ts","frame"} → 有界帧队列（丢旧保新）；
  状态事件 → 结果队列（阻塞写，不丢）。
- RTSP 断线重连（DEGRADED 告警）；视频文件读到尾发 EOF 事件后退出线程。
"""
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .common import (SENTINEL, is_realtime_source, log, open_camera,
                     put_backpressure, put_blocking, put_latest)
from .config import camera_undistort


def _undistorter(calibration: dict):
    if not calibration:
        return lambda frame: frame
    K = np.asarray(calibration["K"], dtype=np.float64)
    dist = np.asarray(calibration.get("dist", []), dtype=np.float64).reshape(-1, 1)

    def und(frame):
        try:
            return cv2.undistort(frame, K, dist)
        except cv2.error as exc:
            raise RuntimeError('去畸变失败，禁止以原帧替代校正帧') from exc

    return und


class RollingBuffer:
    """RTSP 实时流滚动缓冲：按固定时长分段落盘，供振动报警切窗。

    每个实时相机一个实例；capture 读流线程每帧把 (ts, frame) 推入 push()，由它按
    seg_s 切分写入 output/rtsp_buffer/<cam_id>/seg_XXXXXX.mp4（mp4v，原始帧、不叠加），
    并保留最近 keep_s 秒的段。切窗时 cut() 从覆盖 [t0,t1] 的段里拼出片段，按需转 H.264
    供 web 播放。

    ts 口径：必须与该相机 displacement 时序同源（capture 计算的源相对秒），切窗才能对齐。
    """

    def __init__(self, cam_id, output_dir, seg_s=10.0, keep_s=120.0, fps=25.0):
        self.cam_id = cam_id
        self.seg_s = float(seg_s)
        self.keep_s = float(keep_s)
        self.fps = float(fps)
        self.dir = Path(output_dir) / "rtsp_buffer" / cam_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.segs = []            # [{"idx","ts0","ts1","path","fps"}]
        self._writer = None
        self._cur_idx = None
        self._cur_count = 0
        self._lock = threading.Lock()

    def push(self, ts, frame):
        if frame is None:
            return
        try:
            h, w = frame.shape[:2]
            idx = int(ts // self.seg_s)
            with self._lock:
                if self._writer is None or idx != self._cur_idx:
                    self._close()
                    self._cur_idx = idx
                    ts0 = idx * self.seg_s
                    ts1 = ts0 + self.seg_s
                    path = self.dir / f"seg_{idx:06d}.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    vw = cv2.VideoWriter(str(path), fourcc, self.fps, (w, h))
                    if vw.isOpened():
                        self._writer = vw
                        self._cur_count = 0
                        self.segs.append({"idx": idx, "ts0": ts0, "ts1": ts1,
                                          "path": str(path), "fps": self.fps})
                        # 修剪超过 keep_s 的旧段，避免磁盘无限增长
                        cutoff = ts - self.keep_s
                        while self.segs and self.segs[0]["ts1"] < cutoff:
                            old = self.segs.pop(0)
                            try:
                                Path(old["path"]).unlink(missing_ok=True)
                            except Exception:
                                pass
                    else:
                        self._writer = None
                if self._writer is not None:
                    self._writer.write(frame)
                    self._cur_count += 1
        except Exception as exc:
            log("capture", f"滚动缓冲写入失败 {self.cam_id}: {exc}")

    def _close(self):
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None
        # 收尾时把刚结束段的真实 fps 补登（按实际写入帧数），切窗帧↔时映射更准
        if self.segs and self._cur_count:
            self.segs[-1]["fps"] = max(1.0, self._cur_count / self.seg_s)

    def cut(self, t0, t1, out_path, transcode=True):
        from pathlib import Path as _P
        out_path = _P(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            segs = [s for s in self.segs
                    if not (s["ts1"] <= t0 or s["ts0"] >= t1)]
            segs.sort(key=lambda s: s["ts0"])
        if not segs:
            return {"status": "skip", "reason": "缓冲中无覆盖该窗口的片段"}
        probe = cv2.VideoCapture(str(segs[0]["path"]))
        ok, frame0 = probe.read()
        probe.release()
        if not ok or frame0 is None:
            return {"status": "skip", "reason": "首段无法读取"}
        h, w = frame0.shape[:2]
        vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             self.fps, (w, h))
        written = 0
        for s in segs:
            cap = cv2.VideoCapture(str(s["path"]))
            if not cap.isOpened():
                cap.release()
                continue
            i = 0
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                fts = s["ts0"] + i / s["fps"]
                if t0 - 1e-3 <= fts <= t1 + 1e-3:
                    vw.write(fr)
                    written += 1
                i += 1
            cap.release()
        vw.release()
        if written == 0:
            try:
                out_path.unlink(missing_ok=True)
            except Exception:
                pass
            return {"status": "skip", "reason": "窗口内无帧"}
        if transcode:
            try:
                from viz.export import _to_h264
                _to_h264(out_path)
            except Exception as exc:
                log("capture", f"RTSP 片段 H.264 转码失败（保留 mp4v）: {exc}")
        return {"status": "ok", "out": str(out_path), "frames": written}


def _clip_cut_loop(clip_q, buffers, stop_event):
    """消费 clip_q 切窗请求：从对应相机滚动缓冲拼出片段（capture 进程内线程驱动）。"""
    def _do(req):
        cam = req.get("cam_id")
        buf = buffers.get(cam)
        if buf is None:
            return
        try:
            res = buf.cut(req["t0"], req["t1"], req["out_path"],
                         req.get("transcode", True))
            log("capture", f"RTSP 片段切窗 {cam} {req['t0']:.1f}~{req['t1']:.1f}s "
                           f"→ {res.get('status')} {req['out_path']}")
        except Exception as exc:
            log("capture", f"RTSP 片段切窗失败 {cam}: {exc}")

    while not stop_event.is_set():
        try:
            req = clip_q.get(timeout=0.5)
        except Exception:
            continue
        if req is None:
            break
        _do(req)
    # 停止后排空剩余请求（避免漏切末段报警窗口）
    while True:
        try:
            req = clip_q.get_nowait()
        except Exception:
            break
        if req is None:
            break
        _do(req)


LIVE_READY_FRAMES = 3
LIVE_READY_TIMEOUT_S = 6.0


def _has_scene(frame):
    """Reject near-uniform placeholders, not darkness or monochrome by themselves."""
    thumb = cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray, (1, 99))
    return hi - lo > 6


def _camera_loop(cam, out_q, result_q, stop_event, branch, sample_fps,
                 undistort, reconnect_s, block_on_full=False, rolling=None, guard=None, output_dir="output", *, read_timeout=False):
    """单个摄像头的读流线程。out_q=帧队列；result_q=结果队列（事件）。"""
    from .common import now_ts

    cam_id, url = cam["id"], cam["url"]
    realtime = is_realtime_source(url)
    source_label = cam_id if realtime else url
    und = _undistorter(cam.get("calibration")) if undistort else (lambda f: f)
    tag = f"capture-{cam_id}"

    def _event(evt, detail=""):
        put_blocking(result_q, {
            "branch": branch, "kind": "event", "cam_id": cam_id,
            "event": evt, "ts": now_ts(), "detail": detail,
        })

    if guard:
        from . import live_baseline as lb
        folder = Path(output_dir).parent

    frame_counter = 0
    source_offset = 0.0
    epoch = 0
    retries = 0
    dropped = 0

    def retry_or_pause(detail):
        nonlocal retries
        if retries >= 3:
            lb.report(folder, 'disconnected', detail + '；已暂停，请检查视频后重新启动')
            return False
        retries += 1
        lb.report(folder, 'reconnecting', f'{detail}；第 {retries}/3 次尝试重连并复核')
        return not stop_event.wait(reconnect_s)

    while not stop_event.is_set():
        cap = open_camera(url, timeout_ms=6000) if guard or read_timeout else open_camera(url)
        if cap is None:
            if guard:
                if retry_or_pause('无法打开实时视频'):
                    continue
                break
            _event("camera_open_failed", str(source_label))
            log(tag, f"{cam_id} 打开摄像头失败（网络/凭证/通道？），{reconnect_s}s 后重连: {source_label}")
            if not realtime:
                out_q.put(SENTINEL)  # 视频文件打不开：一次性失败即下线
                return
            stop_event.wait(reconnect_s)
            continue

        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        configured_fps = float(cam.get("source_fps") or 0.0)
        src_fps = configured_fps or reported_fps
        if not np.isfinite(src_fps) or src_fps <= 0:
            if branch == "marker":
                if guard:
                    lb.report(folder, 'blocked', '缺少可信源帧率，禁止恢复靶标测量')
                cap.release()
                _event("camera_open_failed", "缺少可信源帧率：请配置 cameras[].source_fps；禁止猜25Hz用于索力")
                out_q.put(SENTINEL)
                return
            src_fps = 25.0
        def mark_ready():
            if guard:
                if guard['restore'] or epoch:
                    lb.report(folder, 'targets', '正在核对历史目标，保留原零点')
                else:
                    lb.report(folder, 'initializing', '本次为手动初始化，分析收尾时校验并保存完整底库')
            _event('camera_connected')
            log(tag, f'{cam_id} 画面已就绪（realtime={realtime}, 源FPS≈{src_fps:.1f}）: {source_label}')

        scene_ready = not realtime
        ready_streak = 0
        if scene_ready:
            mark_ready()
        elif guard:
            lb.report(folder, 'waiting_video', '等待实时画面就绪；灰屏或近纯色帧不参与检测')

        frame_id = frame_counter
        connection_first_id = frame_id
        sample_period = (1.0 / max(1e-6, float(sample_fps))
                         if sample_fps is not None else None)
        next_sample_t = 0.0
        fail_count = 0
        started = time.perf_counter()
        unusable_since = started if realtime else None
        disconnect_detail = '实时视频中断'
        pushed = False

        while not stop_event.is_set():
            if unusable_since is not None and time.perf_counter() - unusable_since >= LIVE_READY_TIMEOUT_S:
                disconnect_detail = '实时画面未就绪（持续灰屏或无有效画面）'
                break
            ok = cap.grab()
            if not ok:
                if guard:
                    break
                fail_count += 1
                if realtime and fail_count >= 30:
                    _event("camera_degraded", "连续 30 次取流失败")
                    log(tag, f"{cam_id} 连续 30 次取流失败，断开并重连")
                    break
                if not realtime:
                    cap.release()
                    _event("camera_eof", str(url))
                    out_q.put(SENTINEL)
                    log(tag, f"视频结束: {url}")
                    return
                continue

            source_t = source_offset + (frame_id - connection_first_id) / src_fps
            if (scene_ready and sample_fps is not None and source_t + 1e-9 < next_sample_t):
                frame_id += 1
                continue  # 抽帧：只 grab 不 retrieve

            ok, frame = cap.retrieve()
            if not ok or frame is None:
                if guard:
                    break
                fail_count += 1
                frame_id += 1  # grab consumed a source frame; retain its missing identity
                continue
            if guard and frame.shape[1::-1] != tuple(guard['size']):
                lb.report(folder, 'blocked', '运行中分辨率变化，禁止继续沿用原零点')
                break
            fail_count = 0

            now = time.perf_counter()
            if realtime:
                if not _has_scene(frame):
                    ready_streak = 0
                    if unusable_since is None:
                        unusable_since = now
                    frame_id += 1
                    continue
                if not scene_ready:
                    ready_streak += 1
                    if ready_streak < LIVE_READY_FRAMES:
                        frame_id += 1
                        continue
                    scene_ready = True
                    next_sample_t = source_t
                    mark_ready()
                unusable_since = None
            arrival_t = now - started
            if guard and retries and arrival_t >= 30 and source_t - source_offset >= 30:
                retries = 0  # Renew the retry budget only after a stable stream.
            # CFR source clock, NOT receive/decode scheduling intervals. PTS remains
            # preferable for VFR streams or unknown upstream loss.
            ts = source_t if branch == "marker" else ((source_offset + arrival_t) if guard else arrival_t) if realtime else source_t
            msg = {"cam_id": cam_id, "frame_id": frame_id, "ts": ts,
                   "source_fps": src_fps, "arrival_t": arrival_t,
                   "time_basis": "source_frame_clock_cfr_assumed",
                   "frame": und(frame)}
            if read_timeout:
                msg['captured_at'] = time.monotonic()
            if guard:
                msg['capture_epoch'] = epoch
            # 实时流滚动缓冲：把同源 ts 的帧推入缓冲，供振动报警切窗复用
            if rolling is not None:
                try:
                    rolling.push(ts, frame)
                except Exception:
                    pass
            if block_on_full:
                # 文件源：背压阻塞写，队列满则等待消费方腾位，绝不丢帧，
                # 保证逐帧分析（marker 亚像素跟踪）的连续性。
                put_backpressure(out_q, msg, stop_event)
            else:
                # 实时源：丢旧保新，限制端到端延迟（丢帧可接受）。
                dropped += put_latest(out_q, msg)
            pushed = True
            if sample_period is not None:
                next_sample_t += sample_period
            frame_id += 1
            if frame_id % 100 == 0:
                log(tag, f"{cam_id} 已取流 {frame_id} 帧（realtime={realtime}，队列累计丢帧={dropped}）")

        frame_counter = frame_id
        # Keep time and frame ids monotonic across reconnect; leave an explicit
        # large gap so spectrum windows cannot bridge the disconnected interval.
        elapsed = time.perf_counter() - started
        decoded_s = (frame_id - connection_first_id) / src_fps
        gap_frames = max(1, int(round((max(0.0, elapsed - decoded_s) + reconnect_s) * src_fps)))
        frame_counter += gap_frames
        source_offset += (frame_id - connection_first_id + gap_frames) / src_fps
        cap.release()
        if guard:
            if not stop_event.is_set() and not (folder / lb.TERMINAL).exists():
                _event('camera_degraded', disconnect_detail + '；禁止跨断流续接旧窗口')
                if pushed:
                    epoch += 1
                if retry_or_pause(disconnect_detail):
                    continue
            break
        if realtime and not stop_event.is_set():
            if disconnect_detail != '实时视频中断':
                _event('camera_degraded', disconnect_detail)
            stop_event.wait(reconnect_s)  # 断线重连循环

    if read_timeout:
        log(tag, f"{cam_id} 实时取流结束，队列累计丢帧={dropped}")
    out_q.put(SENTINEL)


def _service_file_qos(kernel):
    """Only the Windows service's offline worker requests throughput; no affinity or priority changes."""
    import ctypes as ct
    import os

    session = ct.c_uint32()
    if not kernel.ProcessIdToSessionId(os.getpid(), ct.byref(session)):
        raise ct.WinError(ct.get_last_error())
    if session.value != 0:  # Interactive launches keep the user's normal scheduling policy.
        return
    # PROCESS_POWER_THROTTLING_STATE: Version, ControlMask, StateMask.
    # Control EXECUTION_SPEED only; zero in StateMask opts this process out of EcoQoS.
    process_power_throttling = 4
    execution_speed = 1
    state = (ct.c_uint32 * 3)(1, execution_speed, 0)
    current_process = ct.c_void_p(-1)
    if not kernel.SetProcessInformation(current_process, process_power_throttling, state, ct.sizeof(state)):
        raise ct.WinError(ct.get_last_error())
    log('performance', 'Windows 服务：单路文件推理进程已请求 HighQoS')


def configure_file_process():
    import os

    if os.name == 'nt':
        import ctypes
        try:
            _service_file_qos(ctypes.WinDLL('kernel32', use_last_error=True))
        except (AttributeError, OSError) as exc:
            log('performance', f'无法设置文件推理调度，沿用系统默认策略: {exc}')

    # Managed tasks have local weights, no need for online checks at model import.
    os.environ.setdefault('YOLO_OFFLINE', 'true')


def run_file_inference(worker, cfg, cam, result_q, spectrum_q, stop_event, capture_stop, refresh_init,
                       *, engine=None, broker=None):
    """Single managed input: decode and infer within one process."""
    import queue
    if engine is None:
        configure_file_process()
    branch, runtime = cam['task'], cfg['runtime']
    pole = cfg.get('pole', {})
    sample = float(pole.get('sample_fps', 1.0)) if branch == 'pole' else None
    mode = pole.get('measurement', {}).get('mode', 'image_relative')
    undistort = branch == 'pole' and camera_undistort(cam, mode)
    size = int(runtime['queue'][branch + '_frame'])
    live = is_realtime_source(cam['url'])
    frames = queue.Queue(max(1, min(size, 8 if live else 16)))
    ready = threading.Event()
    errors = []

    def decode():
        ready.wait()
        try:
            _camera_loop(cam, frames, result_q, capture_stop, branch, sample, undistort,
                         runtime['capture'].get('reconnect_s', 5.0), block_on_full=not live,
                         guard=runtime['capture'].get('live_baseline') if live else None,
                         output_dir=runtime['output_dir'], read_timeout=live)
        except Exception as exc:
            # Unblock the consumer, then fail its supervised process, not just the thread.
            errors.append(exc)
            frames.put(SENTINEL)

    from .resident import task_thread
    reader = task_thread(decode, name='route-decoder')
    reader.start()
    kwargs = {'spectrum_q': spectrum_q} if branch == 'marker' else {}
    if engine is not None:
        kwargs['engine'] = engine
    pipeline = None
    try:
        if broker is not None:
            from .inference_broker import AnalysisPipeline
            batch = min(broker.max_batch, int(runtime['batch']['marker']['max_frames'])) if branch == 'marker' else 1
            pipeline = kwargs['pipeline'] = AnalysisPipeline(
                broker, engine, frames, live=live, batch=batch, stop_event=stop_event)
        worker(cfg, [cam], {cam['id']: frames}, result_q, stop_event=stop_event,
               refresh_init=refresh_init, ready_event=ready, **kwargs)
    finally:
        # A failed consumer may leave the decoder waiting for ready or a free slot.
        capture_stop.set()
        ready.set()
        if pipeline is not None:
            pipeline.close()
        deadline = time.monotonic() + (9 if live else 3)
        while reader.is_alive() and time.monotonic() < deadline:
            try:
                frames.get_nowait()
            except queue.Empty:
                reader.join(0.05)
        if reader.is_alive():
            log('capture', '解码线程未退出，重建本分支进程')
            import os
            os._exit(1)
    if errors:
        raise RuntimeError('实时视频源解码失败' if live else '视频文件解码失败') from errors[0]


def run_capture(branch: str, cameras: list, frame_queues: dict, result_q,
                stop_event, runtime_cfg: dict, pole_cfg: dict = None,
                ready_event=None, clip_q=None, output_dir="output",
                rtsp_rolling_s=120.0, rtsp_seg_s=10.0):
    """拉流进程入口（每分支一个）。frame_queues: {cam_id: Queue}。

    ready_event: 推理进程预热完成后置位；capture 在其置位前不开始抽帧，
    避免消费方冷启动期间帧被有界队列（丢旧保新）冲掉。
    """
    tag = f"capture-{branch}"
    log(tag, f"启动，摄像头: {[c['id'] for c in cameras]}")

    if ready_event is not None:
        log(tag, "等待推理进程预热（模型编译）就绪…")
        while not ready_event.is_set() and not stop_event.is_set():
            stop_event.wait(0.5)
        if stop_event.is_set():
            for q in frame_queues.values():
                q.put(SENTINEL)
            log(tag, "收到停止信号，放弃启动")
            return
        log(tag, "推理就绪，开始抽帧")

    reconnect_s = float(runtime_cfg.get("reconnect_s", 5.0))
    sample_fps = None
    pole_mode = None
    if branch == "pole":
        sample_fps = float((pole_cfg or {}).get("sample_fps", 1.0))
        pole_mode = ((pole_cfg or {}).get("measurement") or {}).get(
            "mode", "image_relative")
        log(tag, f"抽帧 {sample_fps} fps, pole 测量模式={pole_mode}")

    threads = []
    buffers = {}          # cam_id -> RollingBuffer（仅实时 marker 相机）
    for cam in cameras:
        q = frame_queues[cam["id"]]
        # 去畸变逐相机判定：cameras[].undistort 可覆盖 measurement.mode 的默认值
        cam_undistort = (camera_undistort(cam, pole_mode, tag)
                         if branch == "pole" else False)
        log(tag, f"{cam['id']} 去畸变={cam_undistort}")
        # 文件源（非实时）背压不丢帧；实时源丢旧保新以限制延迟
        block_on_full = not is_realtime_source(cam["url"])
        rolling = None
        # 仅 marker 分支的实时相机需要滚动缓冲（振动报警切窗）；pole 不产振动报警，
        # 且 RTSP 实时流的 ts 与 displacement 同源，切窗才能对齐。
        if clip_q is not None and branch == "marker" and is_realtime_source(cam["url"]):
            rolling = RollingBuffer(cam["id"], output_dir, rtsp_seg_s,
                                    rtsp_rolling_s, 25.0)
            buffers[cam["id"]] = rolling
        t = threading.Thread(
            target=_camera_loop,
            args=(cam, q, result_q, stop_event, branch, sample_fps,
                  cam_undistort, reconnect_s, block_on_full, rolling,
                  runtime_cfg.get("live_baseline"), output_dir),
            daemon=True,
        )
        t.start()
        threads.append(t)
        time.sleep(0.1)  # 错峰打开摄像头

    # 实时源振动报警切窗：由本进程内线程消费 clip_q，从滚动缓冲拼出片段
    if buffers and clip_q is not None:
        threading.Thread(
            target=_clip_cut_loop, args=(clip_q, buffers, stop_event),
            daemon=True).start()

    for t in threads:
        while t.is_alive() and not stop_event.is_set():
            t.join(timeout=0.5)

    # 兜底：确保每条帧队列都收到哨兵（推理进程据此判定该路下线）
    for cam in cameras:
        try:
            frame_queues[cam["id"]].put(SENTINEL, timeout=2.0)
        except Exception:
            pass
    log(tag, "退出")
