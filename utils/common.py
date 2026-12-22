"""公共件：日志、相机打开、队列背压、模型路径选择、JSON 序列化。

本模块（以及 capture/supervisor）绝不 import ultralytics/OpenVINO——
模型只在推理子进程内加载（对齐 JRY_BAA_121422 的 spawn 纪律）。
"""
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]

# 队列哨兵：表示"该通道的发送方已结束"。
SENTINEL = None


def log(tag: str, msg) -> None:
    """统一前缀日志（stdout，spawn 子进程各自打印）。"""
    print(f"[{tag}] {msg}", file=sys.stdout, flush=True)


def open_camera(source, low_latency: bool = True, timeout_ms=None):
    """打开摄像头/RTSP/视频文件源，失败返回 None。

    沿用 marker_subpixel_tracker 的低延迟 RTSP 设置（TCP + nobuffer）。
    """
    value = source
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if low_latency and isinstance(value, str) and value.lower().startswith(("rtsp://", "rtsps://")):
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|probesize;32|analyzeduration;0",
        )
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms] if timeout_ms else []
        cap = cv2.VideoCapture(value, cv2.CAP_FFMPEG, params)
    else:
        cap = cv2.VideoCapture(value)
    if not cap.isOpened():
        cap.release()
        return None
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def is_realtime_source(url) -> bool:
    """RTSP/摄像头编号视为实时源（用墙钟时间戳）；文件用帧号换算时间。"""
    if isinstance(url, int):
        return True
    text = str(url).strip().lower()
    return text.startswith(("rtsp://", "rtsps://", "rtmp://",
                            "http://", "https://")) or text.isdigit()


class FileAnalysisTimer:
    """按路记录受管文件的实际分析时间，不用视频帧时间或任务进程寿命。"""
    def __init__(self, cameras, managed):
        self.files = {c['id'] for c in cameras if managed and not is_realtime_source(c['url'])}
        self.started = {}
        self.elapsed = {}
        self.profile = bool(self.files and len(cameras) == 1)
        self.stage_seconds = {}
        self.frames = 0
        self.pipeline = False
        self.batch_total = self.batch_max = self.batch_count = 0
        self.live_frames = self.live_max = self.live_sum = 0
        self.last_live_report = time.monotonic()

    def pipeline_batch(self, cid, msgs, started, collected, stats, wait):
        self.pipeline = True
        if cid in self.files and started is not None:
            self.started.setdefault(cid, started)
        if not msgs:
            return
        forward, scheduled, batch = stats
        if self.frames == 0 and self.profile:
            log('performance', f'首批前向 {len(msgs)} 帧，{forward:.3f}s')
        self.frames += len(msgs)
        self.batch_count += 1
        self.batch_total += batch
        self.batch_max = max(self.batch_max, batch)
        for stage, delta in [('取帧（生产线程）', collected), ('调度等待', scheduled),
                             ('前向（按帧分摊）', forward), ('测量线程等待', wait)]:
            self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.) + delta

    def pipeline_measured(self, seconds, msgs):
        stage = 'CPU测量（含预览/入队）'
        self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.) + seconds
        if not msgs or 'captured_at' not in msgs[0]:
            return
        now = time.monotonic()
        delays = [now-m['captured_at'] for m in msgs]
        self.live_sum += sum(delays)
        self.live_frames += len(delays)
        self.live_max = max(self.live_max, *delays)
        if now - self.last_live_report >= 10:
            self.report(msgs[0]['cam_id'])
            self.last_live_report = now

    def _batch_detail(self):
        return f'实际合批均值 {self.batch_total / max(self.batch_count, 1):.2f}，最大 {self.batch_max}'

    def timed(self, stage, fn, *args):
        if not self.profile or not self.started:
            return fn(*args)
        before = time.perf_counter()
        try:
            return fn(*args)
        finally:
            seconds = time.perf_counter() - before
            self.stage_seconds[stage] = self.stage_seconds.get(stage, 0.) + seconds
            if stage == '前向' and self.frames == 0:
                log('performance', f'首批前向 {len(args[0])} 帧，{seconds:.3f}s')
            if stage == '前向':
                self.frames += len(args[0])

    def report(self, cid):
        if self.pipeline:
            detail = '，'.join(f'{k} {v:.3f}s' for k, v in self.stage_seconds.items())
            if self.profile and cid in self.started:
                wall = self.elapsed.get(cid, time.monotonic() - self.started[cid])
                log('performance', f'{cid} 分析主循环 {wall:.3f}s / {self.frames} 帧，{detail}，'
                    f'{self._batch_detail()}（并行阶段不可相加；不含频谱尾窗）')
            elif self.live_frames:
                log('performance', f'{cid} 实时已分析 {self.live_frames} 帧，{self._batch_detail()}，'
                    f'解码后至本批测量完成均值 {self.live_sum/self.live_frames:.3f}s / 最大 {self.live_max:.3f}s；{detail}')
        elif self.profile and cid in self.started:
            wall = time.monotonic() - self.started[cid]
            other = max(0., wall - sum(self.stage_seconds.values()))
            detail = '，'.join(f'{k} {v:.3f}s' for k, v in self.stage_seconds.items())
            log('performance', f'{cid} 推理进程共 {self.frames} 帧，{detail}，跟踪/测量等其余处理 {other:.3f}s（不含频谱尾窗）')

    def start(self, cid):
        if cid in self.files and cid not in self.started:
            self.started[cid] = time.monotonic()

    def frame_done(self, cid):
        # 收到 EOF 时可能已在等待其他相机或写预览，保留实际末帧完成时刻。
        if cid in self.started:
            self.elapsed[cid] = time.monotonic() - self.started[cid]


def put_latest(q, item) -> int:
    """实时帧队列保新丢旧；返回本次丢弃的帧数。"""
    from queue import Empty, Full

    dropped = 0
    try:
        q.put_nowait(item)
    except Full:
        try:
            q.get_nowait()
            dropped += 1
        except Empty:
            pass
        try:
            q.put_nowait(item)
        except Full:
            dropped += 1
    return dropped


def put_backpressure(q, item, stop_event, timeout: float = 0.5) -> bool:
    """文件源背压：队列满则阻塞等待空间，绝不丢帧（直至 stop_event 置位）。

    用于离线视频逐帧分析（marker/pole 文件源）。逐帧解码的 marker 必须
    保证每一帧都进入推理，否则有界队列'丢旧保新'会把中段帧挤掉，破坏
    subpixel 连续性与累计位移序列。实时源（RTSP）不应调用本函数，
    改用 put_latest 以丢弃旧帧、限制延迟。
    """
    from queue import Full

    while not stop_event.is_set():
        try:
            q.put(item, timeout=timeout)
            return True
        except Full:
            continue
        except Exception:
            return False
    # 已收到停止信号：最后一搏，超时则放弃该帧
    try:
        q.put(item, timeout=0.5)
        return True
    except Exception:
        return False


def put_blocking(q, item, timeout: float = 5.0) -> bool:
    """结果队列：结果不可丢，阻塞写；超时返回 False（仅日志告警）。"""
    try:
        q.put(item, timeout=timeout)
        return True
    except Exception:
        return False


def get_any(queues, timeout: float):
    """轮询多条帧队列，返回 (cam_id, item)；item 可能是 SENTINEL，无则 None。

    queues 为 [(cam_id, Queue), ...]，按队列数均分超时以保持公平。
    """
    if not queues:
        return None
    per = max(0.005, timeout / max(1, len(queues)))
    for cam_id, q in queues:
        try:
            return cam_id, q.get(timeout=per)
        except Exception:
            continue
    return None


def to_float(v):
    """数值清洗：转为 float，非有限值（NaN/Inf）或不可转返回 None。"""
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def to_float_list(v):
    """数值列表清洗：逐元素 to_float；不可迭代返回 None。"""
    if v is None:
        return None
    try:
        return [to_float(x) for x in v]
    except TypeError:
        return None


def jsonable(obj):
    """numpy → 原生 Python，供 json 序列化。NaN 保留为 null。"""
    import math

    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return str(obj)


def is_openvino_model(path) -> bool:
    path = Path(path)
    return path.is_dir() and any(path.glob("*.xml"))


def select_model_weights(model_cfg: dict, config_dir: Path) -> Path:
    """纯 pathlib 版模型选择：优先 OpenVINO 目录，回退 .pt 权重。

    逻辑对齐 marker_subpixel_tracker 原 select_model_weights，
    但不 import 任何推理框架（Supervisor 安全）。
    """
    candidates = []
    for key in ("openvino_dir", "openvino_model", "openvino_weights"):
        value = model_cfg.get(key)
        if value:
            p = Path(value)
            candidates.append(p if p.is_absolute() else WORKSPACE_ROOT / p)
    configured = model_cfg.get("weights")
    if configured:
        stem = Path(configured).stem
        for name in (f"{stem}_openvino_model",):
            candidates.append(WORKSPACE_ROOT / name)
    for candidate in candidates:
        if is_openvino_model(candidate):
            return candidate
    if configured:
        p = Path(configured)
        p = p if p.is_absolute() else WORKSPACE_ROOT / p
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"未找到可用模型。OpenVINO 候选: {candidates}; "
        f"weights 回退: {configured}"
    )


def now_ts() -> float:
    return time.time()


# ---------------------------------------------------------------------
# 亚像素跟踪点（红十字）统一绘制
#
# 尺寸与线宽**只在这里定义**。此前 viz/render.py 与 utils/persist.py 各抄了一份
# "随靶标框自适应放大"的参数（size = max(18, min(bw,bh)*0.9)），结果是两个文件
# 各自维护、改一处漏一处；且该系数把 34px 的靶标框算成 31px 跨度、线宽 3+黑边 5，
# 比原始的 12px/2 粗大一倍多，画面上十字几乎压满整个框。统一入口后只改下面常量。
# ---------------------------------------------------------------------
CROSS_SIZE_PX = 12       # 十字跨度上限（px）。小靶标按框宽比例收缩，避免压住整个框
# 红色线宽。**不要调到 1**：1px 细线经 JPEG（init_frame.jpg）与 H.264（标注视频）
# 的色度子采样后会被压掉大半，实测只剩 4x4 像素的红点、十字几乎不可见。
CROSS_THICKNESS = 2      # 黑色描边自动取本值 + 1（亮/暗背景都看得见）
CROSS_DOT_RADIUS = 1     # 中心实心点半径，标出亚像素位置（0 = 不画）


def draw_subpixel_cross(img, center, box=None):
    """在 img 上原地画亚像素跟踪中心点：黑描边红十字 + 中心实心点。

    参数:
        img     待绘制图像（原地修改，同时返回）
        center  (cx, cy) 亚像素中心；None/短于 2 元则直接返回
        box     可选 (x1,y1,x2,y2)；给了就让十字随框缩放并留出边距
    """
    if center is None or len(center) < 2:
        return img
    h, w = img.shape[:2]
    px = max(0, min(w - 1, int(round(float(center[0])))))
    py = max(0, min(h - 1, int(round(float(center[1])))))
    size = int(CROSS_SIZE_PX)
    if box is not None and len(box) >= 4:
        bw = abs(int(round(float(box[2]))) - int(round(float(box[0]))))
        bh = abs(int(round(float(box[3]))) - int(round(float(box[1]))))
        # 取框短边的一半，且不小于 8px、不超过上限——大靶标也不会画出巨型十字
        size = int(min(CROSS_SIZE_PX, max(8, min(bw, bh) * 0.5)))
    cv2.drawMarker(img, (px, py), (0, 0, 0),
                   cv2.MARKER_CROSS, size, CROSS_THICKNESS + 1)
    cv2.drawMarker(img, (px, py), (0, 0, 255),
                   cv2.MARKER_CROSS, size, CROSS_THICKNESS)
    if CROSS_DOT_RADIUS > 0:
        cv2.circle(img, (px, py), int(CROSS_DOT_RADIUS), (0, 0, 255), -1)
    return img
