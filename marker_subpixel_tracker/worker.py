"""靶标跟踪分支推理进程（单实例，检测模型仅加载一次）。

流程（对齐 docs/architecture/03_branch_pipelines.svg）：
  滑动攒批（满 max_frames 帧或 timeout 超时，跨摄像头混批）
  → 批量 predict() 前向（模型一份）
  → 按 cam_id 拆分，各自 BYTETracker 关联
  → 持久 ID 持续跟踪（ByteTrack raw id 绑定，box 仅存档不匹配）
  → λmin 锚点窗口选峰 + cornerSubPix 亚像素（复用本包 pipeline/features）
  → mm/px 标定（外圈圆直径；可从 init 恢复）→ 累计位移
  → displacement 记录发 Recorder；位移时序样本发 SpectrumAnalyzer

初始基准持久化：首帧保存 init_frame.jpg + init_state.json（靶标初始位置
+ mm/px 标定值）；重启自动加载，mm/px 立即生效、位移相对 init 参考点延续。
"""
import time
from pathlib import Path

import cv2
import numpy as np

from utils.live_baseline import require_saved_state, allow_measurements, read_report
from utils.common import (SENTINEL, FileAnalysisTimer, get_any, log, now_ts, put_blocking,
                          put_backpressure, select_model_weights, to_float)
from utils.inference import DetInference, make_byte_tracker, tracker_update
from utils.persist import (atomic_write_json, build_init_state, init_paths,
                           load_json, save_anchor_frame)

from .identity import MarkerTrackRegistry


def _save_diameter_debug(root, cam_id, pid, frame_id, frame, box, res,
                         debug, cal, real_diameter_mm):
    """Persist the actual calibration call, never re-run circle detection."""
    camera_dir = Path(root) / "diameter_calibration" / str(cam_id)
    attempt_dir = camera_dir / str(pid) / f"frame_{frame_id:06d}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    source_dir = camera_dir / "source_frames"
    source_dir.mkdir(exist_ok=True)

    def save(path, image):
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise IOError(f"Cannot encode calibration image: {path}")
        encoded.tofile(str(path))

    source_path = source_dir / f"frame_{frame_id:06d}.png"
    if not source_path.exists():
        save(source_path, frame)
    saved = []
    for name, image in debug.items():
        if isinstance(image, np.ndarray):
            save(attempt_dir / f"{name}.png", image)
            saved.append(f"{name}.png")
    full = frame.copy()
    x1, y1, x2, y2 = np.round(box).astype(int)
    cv2.rectangle(full, (x1, y1), (x2, y2), (0, 255, 255), 2)
    if res is not None:
        diameter, (cx, cy), radius = res
        cv2.circle(full, (round(cx), round(cy)), round(radius), (0, 255, 0), 2)
        text = f"{pid} D={diameter:.3f}px ({debug['method']})"
    else:
        text = f"{pid} diameter detection FAILED"
    cv2.putText(full, text, (max(0, x1), max(22, y1-10)),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
    save(attempt_dir / "fit_full.png", full)
    summary = dict(attempts=cal["tried"], samples_px=cal["diams"],
                   mean_diameter_px=float(np.mean(cal["diams"])) if cal["diams"] else None,
                   real_diameter_mm=real_diameter_mm, mm_per_px=cal["mm_per_px"],
                   ready=cal["ready"], last_frame_id=frame_id)
    metadata = dict(frame_id=frame_id, pid=pid, box=_json_value(box),
                    method=debug.get("method"), success=res is not None,
                    included_in_mean=res is not None, result=_json_value(res),
                    diameter_px=float(res[0]) if res is not None else None,
                    circle_center_px=_json_value(res[1]) if res is not None else None,
                    radius_px=float(res[2]) if res is not None else None,
                    source_frame=f"../../source_frames/{source_path.name}",
                    saved_images=saved + ["fit_full.png"],
                    stages={k: _json_value(v) for k, v in debug.items()
                            if not isinstance(v, np.ndarray)},
                    calibration_after_attempt=summary)
    atomic_write_json(attempt_dir / "metadata.json", metadata)
    atomic_write_json(camera_dir / str(pid) / "calibration_summary.json", summary)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class MarkerCameraSession:
    """单个 marker 摄像头的推理上下文。

    封装 ByteTrack、持续跟踪身份、多目标跟踪与 mm/px 标定状态，替代原先
    run_marker_inference 内 states[dict] + 闭包的组织方式。
    """

    def __init__(self, cam, model_cfg, anchor_cfg, runtime,
                 refresh_init, result_q, tag):
        from .tracker import MultiTargetTracker

        self.cam = cam
        self.cam_id = cam["id"]
        self.tag = tag
        self.result_q = result_q
        self.refresh_init = refresh_init
        self.thermal_zero = None
        self.thermal_sample = None
        self.persist_flag = bool(runtime["init"]["persist"])
        self.restore_only = bool(runtime["init"].get("restore_only"))

        self.init_dir, self.state_path, self.frame_path = init_paths(
            runtime["output_dir"], "marker", self.cam_id)
        self.tracker = make_byte_tracker(
            model_cfg.get("tracker", "bytetrack.yaml"))
        # 靶标身份靠 ByteTrack 持续跟踪维持（box 仅存档，不做框匹配）
        self.registry = MarkerTrackRegistry(
            self.cam_id, prefix="M",
            release_after_s=anchor_cfg["release_after_s"],
            relock_max_px=anchor_cfg.get("relock_max_px", 200.0))
        self.multi = MultiTargetTracker(max_age=30)
        self.localizer = None
        self.last_outputs = {}
        self.output_previous = {}
        # pid -> {"tried", "diams", "mm_per_px", "ready", "ref"}
        self.calib = {}
        self.init_done = False
        self.last_frame = None  # 最近一帧，供 finalize_init 重绘首帧图
        self.init_bg_frame = None  # 初始帧背景：首帧采一次，之后只在其上叠加已就绪标定的十字
        self._drawn_key = None  # 上次重绘时的"已就绪标定集合"，变化才重绘（幂等防抖）
        self._init_wait_t0 = None  # 首次成功初始化前的等待计时（未建立则不锁死）

    def handle_init(self, dets, ts):
        """初始化：加载已保存初始状态，或从带检测的帧建立锚点。

        **只有锚点真正建立（或从盘加载成功）后才置 init_done。** 曾无条件
        init_done=True：首帧恰好没检测到目标（RTSP 刚连上曝光未稳、或镜头里
        压根没有靶标）→ ensure_init 永不重试 → 该路整轮零数据且**静默无报错**。
        现改为未建立就持续重试，并每 10s 告警一次，杜绝"无声死亡"。
        """
        if self.init_done:
            return
        saved = load_json(self.state_path) if self.persist_flag else None
        require_saved_state(self, saved)
        if saved and (self.restore_only or not self.refresh_init) and saved.get("cam_id") == self.cam_id:
            self.thermal_zero = saved.get('thermal_zero')
            self.registry.load_targets(saved.get("targets", []), ts)
            for t in saved.get("targets", []):
                bl = t.get("baseline") or {}
                pid = t["pid"]
                self.calib[pid] = {
                    "tried": 0, "diams": [],
                    "mm_per_px": bl.get("mm_per_px"),
                    "ready": bl.get("mm_per_px") is not None,
                    "ref": (np.asarray(bl["center"], dtype=np.float64)
                            if bl.get("center") else None),
                }
            put_blocking(self.result_q, {
                "branch": "marker", "kind": "event", "cam_id": self.cam_id,
                "event": "init_loaded", "ts": now_ts(),
                "detail": f"锚点 {len(saved.get('targets', []))} 个",
            })
            log(self.tag, f"{self.cam_id} 加载持久化初始状态")
            self.init_done = True
            return
        if dets:
            self.registry.ensure_init(dets, ts)
            put_blocking(self.result_q, {
                "branch": "marker", "kind": "event", "cam_id": self.cam_id,
                "event": "init_created", "ts": now_ts(),
                "detail": f"首帧锁定靶标 {len(self.registry.targets)} 个",
            })
            self.init_done = True
            return
        # 本帧无检测：不锁死，下一帧继续尝试；定期告警避免静默
        if self._init_wait_t0 is None:
            self._init_wait_t0 = time.perf_counter()
        waited = time.perf_counter() - self._init_wait_t0
        if waited >= 10.0:
            log(self.tag, f"{self.cam_id} 尚未检测到靶标（已等待 {waited:.0f}s），"
                          f"持续重试初始化——请确认该相机画面中确有靶标")
            self._init_wait_t0 = time.perf_counter()

    def _save_anchors(self):
        """构造带亚像素中心点的锚点 dict，供 save_anchor_frame 画红色十字跟踪点。

        中心取自标定参考点 calib[pid]["ref"]（即各靶标初始亚像素跟踪点），
        与 displacement.jsonl 的 cx/cy 同源；标定未就绪时退化为仅画框（无十字）。
        """
        out = {}
        for pid, a in self.registry.anchors.items():
            item = dict(a)  # 原 {"box": ...}
            cal = self.calib.get(pid)
            if cal and cal.get("ready") and cal.get("ref") is not None:
                item["center"] = [float(v) for v in cal["ref"]]
            out[pid] = item
        return out

    def persist_init(self, frame):
        """首帧图片 + 初始状态（含 mm/px 标定）原子落盘（仅首次运行）。

        背景固定为首帧（init_bg_frame，只在第一次拿到帧时采集一次），但**每个
        靶标标定就绪时都重绘 init_frame.jpg**——把当前所有"已就绪标定"的亚像素
        十字画到同一张首帧背景上。与 pole 分支同一根因同一修法：不再用
        frame_saved 把帧冻结在首个标定就绪时刻（否则后续靶标只更新 json、
        帧停留残缺，直到进程退出 finalize_init 才补全）。
        """
        if not self.registry.initialized or self.registry.loaded_from_disk:
            return
        if frame is not None:
            self.last_frame = frame
            if self.init_bg_frame is None:
                self.init_bg_frame = frame.copy()  # 背景只采一次，保持"首帧"语义
        bg = self.init_bg_frame if self.init_bg_frame is not None else self.last_frame
        # 仅当"已就绪标定集合"变化时才重绘帧（幂等防抖）：本方法在主循环里
        # 逐帧被调，不加防抖会退化成逐帧 JPEG 编码+写盘；新靶标标定就绪必重绘。
        key = tuple(sorted(pid for pid, c in self.calib.items() if c.get("ready")))
        if bg is not None and key != self._drawn_key:
            save_anchor_frame(bg, self._save_anchors(), self.frame_path)
            self._drawn_key = key
        targets = []
        for t in self.registry.to_targets():
            bl = None
            cal = self.calib.get(t["pid"])
            if cal and cal.get("ready"):
                bl = {"center": ([float(v) for v in cal["ref"]]
                                if cal["ref"] is not None else None),
                      "mm_per_px": cal.get("mm_per_px")}
            targets.append({**t, "baseline": bl})
        state = build_init_state(self.cam_id, 'marker', targets)
        state['thermal_zero'] = self.thermal_zero
        atomic_write_json(self.state_path, state)

    def finalize_init(self):
        """退出时用最终锚点集重绘 init_frame.jpg 并重写 state，确保两者一致。

        与 persist_init 共用同一首帧背景（init_bg_frame）；运行期内已随标定
        逐步重绘过，这里做最后一次一致性收尾（帧与 json 始终同源一致）。
        """
        if not self.registry.initialized or self.registry.loaded_from_disk:
            return
        bg = self.init_bg_frame if self.init_bg_frame is not None else self.last_frame
        if bg is not None:
            save_anchor_frame(bg, self._save_anchors(), self.frame_path)
        targets = []
        for t in self.registry.to_targets():
            bl = None
            cal = self.calib.get(t["pid"])
            if cal and cal.get("ready"):
                bl = {"center": ([float(v) for v in cal["ref"]]
                                if cal["ref"] is not None else None),
                      "mm_per_px": cal.get("mm_per_px")}
            targets.append({**t, "baseline": bl})
        state = build_init_state(self.cam_id, 'marker', targets)
        state['thermal_zero'] = self.thermal_zero
        atomic_write_json(self.state_path, state)

def run_marker_inference(cfg: dict, cameras: list, frame_queues: dict, result_q,
                         spectrum_q, stop_event, refresh_init: bool = False,
                         ready_event=None, engine=None, pipeline=None):
    """靶标分支推理进程入口。"""
    from .features import measure_outer_diameter_px
    from .pipeline import localize_one
    from .continuous_localization import ContinuousLocalizer

    tag = "marker-inf"
    model_cfg = cfg["models"]["marker_det"]
    weights = select_model_weights(model_cfg, Path(cfg["_config_dir"]))
    log(tag, f"模型: {weights}")

    marker_cfg = cfg.get("marker", {})
    loc_cfg = marker_cfg.get("localization", {})
    calib_cfg = marker_cfg.get("calibration", {})
    runtime = cfg["runtime"]
    live_guard = runtime["capture"].get("live_baseline") if runtime.get("managed_run") else None
    anchor_cfg = runtime["init"]["anchor"]
    max_frames = int(runtime["batch"]["marker"]["max_frames"])
    batch_timeout = float(runtime["batch"]["marker"]["timeout_ms"]) / 1000.0

    real_diameter_mm = float(calib_cfg.get("real_diameter_mm", 100.0))
    calib_frames = int(calib_cfg.get("frames", 8))
    calib_min = int(calib_cfg.get("min_frames", 1))

    from dashboard_environment import EnvironmentService
    import threading
    thermal_service = EnvironmentService(Path(__file__).resolve().parents[1], runtime['output_dir'], {},
                                         force_path=marker_cfg.get('cable_force_config'))
    file_sample = thermal_service.temperature_snapshot(False)
    from utils.common import is_realtime_source
    live_ids = {c['id'] for c in cameras if is_realtime_source(c.get('url', ''))}
    live_sample = [dict(file_sample, basis='weather_unavailable_design_assumption')]
    if live_ids:
        weather_ready = threading.Event()
        def refresh_weather():
            while not stop_event.is_set():
                live_sample[0] = thermal_service.temperature_snapshot(True)
                weather_ready.set()
                if stop_event.wait(30):
                    return
        threading.Thread(target=refresh_weather, daemon=True, name='weather-sample').start()

    if engine is None:
        engine = DetInference.from_config(weights, model_cfg, tag)
        warm_start = time.perf_counter()
        engine.warmup()
        log(tag, f'模型预热 {time.perf_counter()-warm_start:.3f}s')
    # 首次取温与模型预热并行，避免天气尚未返回就永久锁定设计温度零点。
    if live_ids and not weather_ready.wait(timeout=5.0):
        log(tag, '首次天气查询超时，暂用设计温度，后台继续更新')
    if ready_event is not None:
        ready_event.set()
        log(tag, "模型就绪，已通知 capture 开始抽帧")

    sessions = {
        cam["id"]: MarkerCameraSession(
            cam, model_cfg, anchor_cfg, runtime, refresh_init, result_q, tag)
        for cam in cameras
    }

    for session in sessions.values():
        session.localizer = ContinuousLocalizer(loc_cfg.get("ecc", {}))
        session.localizer.attach_init(session.init_dir, session.cam_id)
        if session.localizer.enabled:
            # fixed 依赖同一套稳定 pid，ECC 启用时身份初始化必须一起恢复。
            session.persist_flag = True

    last_candidate = {}

    def emit(session, msg, record, frame_pids, frame_records):
        pid = record["pid"]
        if msg.get("tracking_discontinuity"):
            record.update(continuous=False, measurement_valid=False,
                          reason="capture_discontinuity_reinitializing")
        record.update({k: msg[k] for k in ("capture_sequence", "capture_epoch") if k in msg})
        previous = session.output_previous.get(pid)
        record["dx_px"] = record["dy_px"] = None
        if (previous is not None
                and previous["frame_id"] + 1 == record["frame_id"]
                and previous.get("measurement_valid")
                and record.get("measurement_valid")
                and previous.get("raw_track_id") == record.get("raw_track_id")
                and previous.get("cx") is not None
                and record.get("cx") is not None):
            record["dx_px"] = float(record["cx"] - previous["cx"])
            record["dy_px"] = float(record["cy"] - previous["cy"])
        record.update({k: msg.get(k) for k in ("source_fps", "time_basis", "arrival_t")})
        if getattr(session.localizer, 'fixed_readonly', False):
            entry = session.localizer.fixed_entries.get(pid, {})
            record['restored_reference_frame_id'] = entry.get('reference', {}).get('frame_id')
        if record.get('source') == 'baseline_initial' and not session.registry.loaded_from_disk:
            if session.thermal_zero is None:
                session.thermal_zero = {'by_pid': {}}
            session.thermal_zero['by_pid'][pid] = thermal_service.zero_snapshot(session.thermal_sample)
            session._drawn_key = None
        saved_zero = session.thermal_zero or {}
        zero = saved_zero.get('by_pid', {}).get(pid, saved_zero)
        record['thermal_sample'] = session.thermal_sample
        record['load_anomaly'] = bool(msg.get('load_anomaly') or session.cam.get('load_anomaly') or msg.get('static_applicable') is False)
        record['zero_sag_mm'] = zero.get('sag_by_pid_mm', {}).get(pid)
        record['zero_temperature_c'] = zero.get('temperature_c')
        record['zero_basis'] = zero.get('basis', 'legacy_design_assumption')
        fixed = getattr(session.localizer, 'fixed_entries', {}).get(pid, {}).get('reference', {})
        record['elongation'] = thermal_service.frame_tension(record, fixed.get('frame_id'))
        if runtime.get('managed_run') and record.get('measurement_valid') and record.get('continuous'):
            from utils.result_store import candidate
            import cv2
            window = int(msg['ts'] // marker_cfg['fft']['window_s'])
            key = (session.cam_id, pid)
            if last_candidate.get(key) != window:
                representative = msg['frame'].copy()
                x, y, u, v = map(int, record['box'])
                cv2.rectangle(representative, (x, y), (u, v), (0, 220, 255), 3)
                cv2.putText(representative, f"{pid}  t={msg['ts']:.2f}s", (x, max(25,y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
                timer.timed('告警候选图', candidate, runtime['output_dir'], f'w{window}_{pid}.jpg', representative)
                last_candidate[key] = window
        record = _json_value(record)
        session.output_previous[pid] = record.copy()
        session.last_outputs[pid] = record.copy()
        timer.timed('结果入队', put_blocking, result_q, {
            "branch": "marker", "kind": "displacement",
            "cam_id": session.cam_id, "ts": float(msg["ts"]), "data": record,
        })
        frame_pids.append(pid)
        if frame_records is not None:
            frame_records.append(record)
        if spectrum_q is not None and record.get("cum_dx_mm") is not None:
            timer.timed('频谱入队', put_backpressure, spectrum_q, {
                **record,
                "cam_id": session.cam_id, "t": float(msg["ts"]),
                "dx_mm": record["cum_dx_mm"], "dy_mm": record["cum_dy_mm"],
                "dx_px": record["cum_dx_px"], "dy_px": record["cum_dy_px"],
            }, stop_event)

    capture_epochs = {}
    pending_spectrum_restart = set()
    timer = FileAnalysisTimer(cameras, runtime.get('managed_run'))
    online = {c["id"] for c in cameras}
    queues = [(c["id"], frame_queues[c["id"]]) for c in cameras]
    log(tag, f"启动，摄像头: {sorted(online)}")

    # 文件源相机处理完成事件（收到该路 SENTINEL 且批次算完才发），供 supervisor
    # 即时导出标注视频，无需等 main 整体退出；流源永不收到 SENTINEL，故永不发。
    #
    # 为何走 result_q 事件而非推理端直接写文件：标注视频读的是 **Recorder 落盘的
    # jsonl**，"推理算完"≠"Recorder 写完"。把 camera_done 排在该路所有记录之后
    # （result_q 是 FIFO），由 Recorder 收到时亲自写 .rec_done —— 完成标记由
    # 最后一环发出，才是确定性事件。绝不靠"jsonl 不增长了"去猜：无目标时段不写
    # 行，jsonl 会长时间不增长，那个判据会误判成"已完成"。
    done_pending = set()

    def _flush_done():
        while done_pending:
            cid = done_pending.pop()
            timer.report(cid)
            try:
                # 通知 Recorder：该路推理消息已全部发出；同时通知频谱进程
                # 结算该文件尾段。Recorder 要等两路完成信号都到齐后再写
                # .rec_done，避免频谱结果尚未落盘就提前关闭该相机文件。
                if spectrum_q is not None:
                    put_blocking(result_q, {
                        "branch": "marker", "kind": "camera_inference_done",
                        "cam_id": cid, "ts": now_ts()})
                    put_blocking(spectrum_q, {
                        "branch": "marker", "kind": "camera_done",
                        "cam_id": cid, "ts": now_ts(),
                        "analysis_started": timer.started.get(cid),
                        "discard_partial": bool(live_guard and read_report(
                            Path(runtime["output_dir"]).parent).get("phase") in
                            ("blocked", "disconnected", "reconnecting", "checking", "targets")),
                    })
                else:
                    put_blocking(result_q, {
                        "branch": "marker", "kind": "camera_done",
                        "analysis_elapsed_s": timer.elapsed.get(cid),
                        "cam_id": cid, "ts": now_ts()})
                log(tag, f"{cid} 推理完成，已发 camera_done 事件")
            except Exception as exc:
                log(tag, f"{cid} 完成事件发送失败: {exc}")
            # 文件源相机已结束，且上一轮 batch 已消费其残留帧 → 安全回收推理会话，
            # 释放内存/图像引用，资源回归进程共享池供其他实时流/视频文件复用
            # （进程因 RTSP 长驻不退出，死资源须显式回收）。
            _sess = sessions.pop(cid, None)
            if _sess is not None:
                try:
                    _sess.finalize_init()
                except Exception:
                    pass

    # ---- 实时叠加（仅本地 GUI 调试用）----
    # 复用 viz.render._draw_marker，保证与离线标注视频视觉一致（黄框/红十字/
    # M1/M2+raw id+d=()mm+mm/px 标签）。GUI 窗口仅在 runtime.display=true 时启用；
    # 默认 headless（display=false），生产/服务器环境不受影响。无显示器环境用
    # 一次性 probe 检测，失败则优雅降级关闭窗口，绝不崩溃。
    # 注意：main 进程不向磁盘/Web 发布任何实时帧——Web 大屏的实时画面由
    # dashboard 直接拉 RTSP 子码流显示（见 dashboard.py），两进程解耦。
    _disp_cv2 = None
    try:
        from viz.render import _draw_marker
    except Exception:
        draw_marker = None
    else:
        draw_marker = _draw_marker
    if bool(runtime.get("display", False)):
        import cv2 as _disp_cv2
        try:
            _disp_cv2.namedWindow("__probe__", _disp_cv2.WINDOW_AUTOSIZE)
            _disp_cv2.destroyWindow("__probe__")
            log(tag, "实时叠加窗口已启用")
        except Exception as exc:  # noqa: BLE001
            log(tag, f"display=true 但无法创建 GUI 窗口（环境无显示器？），"
                      f"已自动关闭实时显示: {exc}")
            _disp_cv2 = None

    try:
        while online and not stop_event.is_set():
            # ---- 滑动攒批：满 N 帧或超时 ----
            _flush_done()  # 上一轮批次已处理完的相机，发完成事件（略延迟 1 轮，无碍）
            if pipeline is not None:
                cid = cameras[0]['id']
                before = time.monotonic()
                msgs, predicted, eof, started, collected, stats = pipeline.take()
                timer.pipeline_batch(cid, msgs, started, collected, stats, time.monotonic() - before)
                if eof:
                    online.discard(cid)
                    done_pending.add(cid)
                batch, total = ({cid: msgs} if msgs else {}), len(msgs)
            else:
                batch = {}  # cam_id -> list of frame msgs
                batch_t0 = None
                total = 0
                while total < max_frames:
                    timeout = 1.0 if total == 0 else max(
                        0.01, batch_t0 + batch_timeout - time.perf_counter())
                    got = timer.timed('取帧等待', get_any, queues, timeout)
                    if got is None:
                        # 单路离线视频等满批或 EOF，避免临时解码抖动触发不同批形状的 GPU 编译。
                        if total and online and len(cameras) == 1 and timer.files and not stop_event.is_set():
                            continue
                        break
                    cam_id, item = got
                    if item is SENTINEL:
                        online.discard(cam_id)
                        queues = [(cid, q) for cid, q in queues if cid != cam_id]
                        log(tag, f"{cam_id} 下线（剩余 {sorted(online)}）")
                        done_pending.add(cam_id)
                        # 会话回收不在此处：本批 batch 可能已含该相机残留帧，须先处理完。
                        # 推迟到 _flush_done 发完 camera_done 后回收（见 _flush_done）。
                        continue
                    if cam_id in online:
                        timer.start(cam_id)
                        batch.setdefault(cam_id, []).append(item)
                        total += 1
                        if batch_t0 is None:
                            batch_t0 = time.perf_counter()
            if total == 0:
                continue

            cpu_started = time.monotonic()
            for cam_id, msgs in batch.items():
                session = sessions[cam_id]
                frames = [m["frame"] for m in msgs]
                try:
                    results = predicted if pipeline is not None else timer.timed('前向', engine.predict, frames)
                except Exception as exc:  # noqa: BLE001
                    log(tag, f"{cam_id} 前向失败，本批输出保持值: {exc}")
                    results = [None] * len(frames)
                if not isinstance(results, list):
                    results = [results]
                if len(results) < len(frames):
                    log(tag, f"{cam_id} 推理结果不足，缺失帧输出保持值")
                    results.extend([None] * (len(frames) - len(results)))
                for msg, frame, result in zip(msgs, frames, results):
                    if live_guard and msg['capture_epoch'] != capture_epochs.setdefault(cam_id, 0):
                        capture_epochs[cam_id] = msg['capture_epoch']
                        session = sessions[cam_id] = MarkerCameraSession(
                            session.cam, model_cfg, anchor_cfg, runtime, False, result_q, tag)
                        session.restore_only = True  # Reconnect must never collect another zero.
                        session.localizer = ContinuousLocalizer(loc_cfg.get("ecc", {}))
                        session.localizer.attach_init(session.init_dir, session.cam_id)
                        for key in [key for key in last_candidate if key[0] == cam_id]:
                            del last_candidate[key]
                        pending_spectrum_restart.add(cam_id)
                        if spectrum_q is not None:
                            put_backpressure(spectrum_q, {'kind':'capture_break','cam_id':cam_id,
                                                         't':msg['ts']}, stop_event)
                    elif msg.get("reset_session") and not runtime.get("managed_run"):
                        session.finalize_init()
                        # Keep every capture epoch's initialization isolated: a
                        # reconnect must not restore the previous fixed template.
                        epoch_runtime = dict(runtime)
                        epoch_runtime["output_dir"] = str(
                            Path(runtime["output_dir"]) / "capture_epochs" /
                            str(cam_id) / str(msg.get("capture_epoch", msg["frame_id"])))
                        session = MarkerCameraSession(
                            session.cam, model_cfg, anchor_cfg, epoch_runtime,
                            True, result_q, tag)
                        session.localizer = ContinuousLocalizer(loc_cfg.get("ecc", {}))
                        session.localizer.attach_init(session.init_dir, session.cam_id)
                        if session.localizer.enabled:
                            session.persist_flag = True
                        sessions[cam_id] = session
                    elif msg.get("tracking_discontinuity"):
                        # Preserve identities/calibration but never bridge an ECC gap.
                        session.localizer = ContinuousLocalizer(loc_cfg.get("ecc", {}))
                        session.localizer.attach_init(session.init_dir, session.cam_id)
                        session.output_previous.clear()
                    dets = []
                    if result is not None:
                        try:
                            dets = tracker_update(session.tracker, result, frame)
                        except Exception as exc:
                            log(tag, f"{cam_id} 跟踪更新失败，本帧输出保持值: {exc}")
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    session.thermal_sample = live_sample[0] if cam_id in live_ids else file_sample
                    from utils.target_guard import inspect_frame, safe_mapping
                    def verify_target(pid, det):
                        if session.localizer.enabled and (session.localizer.fixed_readonly or
                                session.localizer.states.get(pid, {}).get('fixed') is not None):
                            return session.localizer.verify_fixed(pid, gray, det['box'])
                        center, _, valid = localize_one(frame, det['box'], loc_cfg, None, None, True)
                        return center is not None and valid
                    if not inspect_frame(session, runtime, msg, frame, result, dets,
                                         thermal_service.config['paired_spans'], verify_target):
                        continue
                    if not allow_measurements(session, live_guard, session.registry.targets, dets, 'raw_id', loaded=session.registry.loaded_from_disk, validate=verify_target):
                        continue
                    if cam_id in pending_spectrum_restart:
                        pending_spectrum_restart.remove(cam_id)
                        if spectrum_q is not None:
                            # Start the next complete window only after target verification.
                            put_backpressure(spectrum_q, {'kind':'capture_break','cam_id':cam_id,
                                                         't':msg['ts']}, stop_event)
                    mapping = safe_mapping(session, runtime, msg, frame, result, dets, verify_target)
                    session.multi.prune(msg["frame_id"])
                    frame_pids = []
                    frame_records = [] if _disp_cv2 is not None else None

                    for det in dets:
                        pid = mapping.get(det["id"])
                        if pid is None or pid in frame_pids:
                            continue
                        prev = session.multi.previous(pid)
                        prev_center = prev[0] if prev else None
                        prev_box = prev[1] if prev else None
                        # 上一帧不是连续测量 -> 本帧处于重捕获态，localize_one
                        # 放宽残差门槛（滞回），防 3px 死阈值长期拒收正确候选。
                        recapture = prev is not None and not session.multi.is_fresh(
                            pid, int(msg["frame_id"]))
                        baseline_center, lm, baseline_continuous = localize_one(
                            frame, det["box"], loc_cfg, prev_center, prev_box,
                            recapture)
                        # baseline 状态只接受自身可靠结果，不能被 ECC 或保持值污染。
                        if baseline_center is not None and baseline_continuous:
                            session.multi.record(pid, baseline_center, np.asarray(
                                det["box"], dtype=np.float32), msg["frame_id"])
                        localized = session.localizer.resolve(
                            pid, gray, det["box"], baseline_center,
                            baseline_continuous, int(msg["frame_id"]), det["id"])
                        center = localized.get("center")
                        if center is not None:
                            center = np.asarray(center, dtype=np.float64)
                        measurement_valid = bool(localized.get("measurement_valid", False))
                        continuous = bool(localized.get("continuous", False) and measurement_valid)

                        # ---- mm/px 标定（首帧自标定，或从 init 恢复）----
                        cal = session.calib.setdefault(pid, {
                            "tried": 0, "diams": [], "mm_per_px": None,
                            "ready": False, "ref": None})
                        if (not cal["ready"] and center is not None
                                and cal["tried"] < calib_frames):
                            cal["tried"] += 1
                            if calib_cfg.get("save_debug", False):
                                res, diameter_debug = measure_outer_diameter_px(
                                    frame, det["box"], return_debug=True)
                            else:
                                res = measure_outer_diameter_px(frame, det["box"])
                            if res is not None:
                                cal["diams"].append(float(res[0]))
                            if (len(cal["diams"]) >= calib_min
                                    or (cal["tried"] >= calib_frames and cal["diams"])):
                                cal["mm_per_px"] = real_diameter_mm / float(
                                    np.mean(cal["diams"]))
                                cal["ready"] = True
                                log(tag, f"{cam_id} {pid} mm/px="
                                         f"{cal['mm_per_px']:.6f}")
                            if calib_cfg.get("save_debug", False):
                                _save_diameter_debug(
                                    runtime["output_dir"], cam_id, pid,
                                    int(msg["frame_id"]), frame, det["box"],
                                    res, diameter_debug, cal, real_diameter_mm)

                        if center is not None and measurement_valid and cal["ref"] is None:
                            cal["ref"] = center.copy()
                        cum_dx_px = cum_dy_px = None
                        cum_dx = cum_dy = None
                        if center is not None and cal["ref"] is not None:
                            cum_dx_px, cum_dy_px = map(float, center - cal["ref"])
                            if cal["ready"] and cal["mm_per_px"] is not None:
                                cum_dx = cum_dx_px * cal["mm_per_px"]
                                cum_dy = cum_dy_px * cal["mm_per_px"]

                        record = {
                            "frame_id": int(msg["frame_id"]),
                            "ts": float(msg["ts"]),
                            "pid": pid, "raw_track_id": int(det["id"]),
                            "conf": float(det["conf"]),
                            "cx": to_float(center[0]) if center is not None else None,
                            "cy": to_float(center[1]) if center is not None else None,
                            "dx_px": None, "dy_px": None,
                            "detected": True,
                            "baseline_cx": (to_float(baseline_center[0])
                                            if baseline_center is not None else None),
                            "baseline_cy": (to_float(baseline_center[1])
                                            if baseline_center is not None else None),
                            "baseline_continuous": bool(baseline_continuous),
                            "baseline_lambda_min": to_float(lm),
                            "cum_dx_px": cum_dx_px, "cum_dy_px": cum_dy_px,
                            "continuous": bool(continuous),
                            "lambda_min": to_float(lm),
                            "cum_dx_mm": to_float(cum_dx), "cum_dy_mm": to_float(cum_dy),
                            "mm_per_px": to_float(cal["mm_per_px"]),
                            "box": [float(v) for v in det["box"]],
                        }
                        record.update({key: value for key, value in localized.items()
                                       if key != "center"})
                        record["measurement_valid"] = measurement_valid
                        record["continuous"] = continuous
                        emit(session, msg, record, frame_pids, frame_records)

                    # 只保持已有实际输出，不伪造检测，也不向身份注册器提交伪框。
                    for pid, previous in list(session.last_outputs.items()):
                        if pid in frame_pids:
                            continue
                        held = session.localizer.hold(pid, int(msg["frame_id"]))
                        record = previous.copy()
                        record.update({key: value for key, value in held.items()
                                       if key != "center"})
                        record.update({
                            "frame_id": int(msg["frame_id"]), "ts": float(msg["ts"]),
                            "conf": 0.0, "detected": False, "identity_blocked": True,
                            "measurement_valid": False, "continuous": False,
                            "baseline_cx": None, "baseline_cy": None,
                            "baseline_continuous": False, "baseline_lambda_min": None,
                            "lambda_min": None,
                        })
                        emit(session, msg, record, frame_pids, frame_records)

                    timer.frame_done(cam_id)
                    # 快照包含保持目标，避免缺检测时清掉最后可靠输出。
                    timer.timed('结果入队', put_blocking, result_q, {
                        "branch": "marker", "kind": "frame_snapshot",
                        "cam_id": cam_id, "ts": float(msg["ts"]),
                        "data": {"frame_id": int(msg["frame_id"]),
                                 "pids": sorted(set(frame_pids))},
                    })
                    # 仅本地 GUI 调试绘制整帧，不写分析预览图。
                    if _disp_cv2 is not None:
                        _disp = frame.copy()
                        _dh, _dw = frame.shape[:2]
                        if draw_marker is not None:
                            for rec in frame_records:
                                draw_marker(_disp, rec, _dw, _dh)
                        _disp_cv2.imshow(f"marker:{cam_id}", _disp)
                        _disp_cv2.waitKey(1)

                    # 首次运行：标定就绪后持久化初始数据
                    if (session.registry.initialized
                            and not session.registry.loaded_from_disk):
                        session.persist_init(frame)
            if pipeline is not None:
                timer.pipeline_measured(time.monotonic() - cpu_started, msgs)
    finally:
        _flush_done()  # 通知频谱进程结算尾窗。
        if _disp_cv2 is not None:
            try:
                _disp_cv2.destroyAllWindows()
            except Exception:
                pass
        for session in sessions.values():
            try:
                session.finalize_init()
            except Exception:
                pass
        if spectrum_q is not None:
            try:
                spectrum_q.put(SENTINEL, timeout=2.0)
            except Exception:
                pass
        log(tag, "退出")
