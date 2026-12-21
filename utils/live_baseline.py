"""Fail-closed fixed-background gate for managed live measurements."""
import json
import time

from .persist import atomic_write_json
from pathlib import Path

import cv2
import numpy as np

REFERENCE = 'live_reference.jpg'
CURRENT = 'live_current.jpg'
REPORT = 'baseline-review.json'
TERMINAL = 'baseline-review-stop.json'
FRAMES = 3


def report(folder, phase, detail):
    path = Path(folder) / (TERMINAL if phase in ('blocked', 'disconnected') else REPORT)
    atomic_write_json(path, dict(phase=phase, detail=detail))


def read_report(folder):
    for name in (TERMINAL, REPORT):
        try:
            return json.loads((Path(folder) / name).read_text(encoding='utf8'))
        except (OSError, ValueError):
            pass
    return {}


def saved_targets(raw, cid, task, mode=None):
    def check(ok):
        if not ok:
            raise ValueError('invalid baseline state')

    def vector(value, n):
        return isinstance(value, list) and len(value) == n and all(
            type(v) in (int, float) and np.isfinite(v) for v in value)

    try:
        state = json.loads(raw)
        check(state['cam_id'] == cid and state['branch'] == task)
        targets = state['targets']
        check(isinstance(targets, list) and targets)
        seen = set()
        for target in targets:
            pid, box, zero = (target[k] for k in ('pid','box','baseline'))
            check(isinstance(pid, str) and pid and pid not in seen)
            seen.add(pid)
            check(vector(box,4) and box[2] > box[0] and box[3] > box[1])
            if task == 'marker':
                check(vector(zero['center'], 2) and vector([zero['mm_per_px']], 1) and zero['mm_per_px'] > 0)
            else:
                n = {'image_relative': 5, 'world_3d': 6}.get(zero['mode'])
                check(n and (mode is None or mode == zero['mode']) and vector(zero['values'], n))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('历史基准的身份、目标或原零点不完整，禁止启动') from exc
    return targets


def measurement_roi(roi, calibration):
    """Conservative bounds in corrected coordinates for checking target overlap."""
    x, y, w, h = roi
    points = np.stack(np.meshgrid(np.linspace(x,x+w,17), np.linspace(y,y+h,17)), -1).reshape(-1,1,2)
    k = np.asarray(calibration['K'], dtype=float)
    coords = cv2.undistortPoints(points, k, np.asarray(calibration['dist'], dtype=float), P=k).reshape(-1,2)
    if not np.all(np.isfinite(coords)):
        raise ValueError('固定背景区域无法转换到校正画面')
    lo = np.floor(coords.min(axis=0)).astype(int) - 3
    hi = np.ceil(coords.max(axis=0)).astype(int) + 3
    return [*map(int,lo),*map(int,hi-lo)]


def check_roi_targets(roi, targets):
    x, y, w, h = roi
    for item in targets:
        a, b, c, d = item['box']
        if min(c, x+w) > max(a, x) and min(d, y+h) > max(b, y):
            raise ValueError('固定背景区域覆盖待测目标，请重新核对区域')


def save_image(path, frame):
    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 98])
    if not ok:
        raise ValueError('无法保存复核图像')
    temp = path.with_suffix('.jpg.tmp')
    temp.write_bytes(encoded.tobytes())
    temp.replace(path)


def crop(frame, roi, size):
    x, y, w, h = roi
    if frame.shape[1::-1] != tuple(size) or x+w > size[0] or y+h > size[1]:
        raise ValueError('实时分辨率变化或固定背景区域越界')
    return cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)


def require_texture(gray):
    h, w = gray.shape
    for patch in (gray[:h//2,:w//2], gray[h//2:,:w//2], gray[:h//2,w//2:], gray[h//2:,w//2:]):
        corners = cv2.goodFeaturesToTrack(patch, 16, 0.02, 6)
        if corners is None or len(corners) < 6 or float(patch.std()) < 8:
            raise ValueError('固定背景纹理不足，请选择有分散特征的静止区域')


def compare(reference, current):
    require_texture(current)
    try:
        score, transform = cv2.findTransformECC(
            reference, current, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6))
    except cv2.error as exc:
        raise ValueError('固定背景无法可靠对齐') from exc
    h, w = reference.shape
    points = np.array([[0,0], [w-1,0], [0,h-1], [w-1,h-1]], dtype=float)
    shift = np.max(np.linalg.norm(points @ transform[:,:2].T + transform[:,2] - points, axis=1))
    if not np.isfinite(score) or not np.isfinite(shift) or score < .94 or shift > .75:
        raise ValueError(f'固定背景与原图不一致（相关度 {score:.2f}，区域最大偏差 {shift:.2f} px）')


def verify_connection(cap, stop, fps, guard, init, folder):
    """Validate on the same decoder which feeds inference; no probe/launch race."""
    restored = guard['restore']
    report(folder, 'checking', '正在核对实时固定背景')
    first = None
    reference = None
    if restored:
        raw = cv2.imdecode(np.frombuffer((init / REFERENCE).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError('基准原图不可读取')
        reference = crop(raw, guard['roi'], guard['size'])
        require_texture(reference)
    for i in range(FRAMES):
        # Separate observations in source time; avoid three adjacent high-rate frames.
        for _ in range(max(0, min(60, round(fps * .2)) - 1) if i else 0):
            if stop.is_set():
                return False
            if not cap.grab():
                raise ConnectionError('复核期间视频断流')
        if stop.is_set():
            return False
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ConnectionError('无法取得实时复核画面')
        if i == 0:
            save_image(init / CURRENT, frame)
        gray = crop(frame, guard['roi'], guard['size'])
        if reference is None:
            first = frame
            reference = gray
            require_texture(reference)
        else:
            compare(reference, gray)
    if not restored:
        save_image(init / REFERENCE, first)
    report(folder, 'targets' if restored else 'ready',
           '固定背景通过，正在核对历史目标' if restored else '固定背景已验证，正在建立首次基准')
    return True


class TargetReview:
    """Confirm unambiguous, stable one-to-one identities before any result is emitted."""
    def __init__(self, task, folder, targets, roi=None):
        self.task = task
        self.folder = folder
        self.targets = targets
        self.roi = roi
        self.started = time.monotonic()
        self.previous = None
        self.count = 0
        self.accepted = None

    def observe(self, dets, validate=None):
        if self.roi is not None:
            check_roi_targets(self.roi, dets)
        candidates = {}
        for pid, anchor in self.targets.items():
            a = np.asarray(anchor['box'], dtype=float)
            valid = []
            for det in dets:
                b = np.asarray(det['box'], dtype=float)
                size = a[2:] - a[:2]
                ratio = (b[2:] - b[:2]) / np.maximum(size, 1)
                if self.task == 'pole':
                    area = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
                    match = area / max(1, np.prod(size) + np.prod(b[2:]-b[:2])-area) >= .55
                else:
                    distance = np.linalg.norm((b[:2]+b[2:] - a[:2]-a[2:]) / 2)
                    match = distance <= max(3, min(size) * .65) and np.all((ratio >= .65) & (ratio <= 1.5))
                if match:
                    valid.append(det)
            if len(valid) == 1 and (validate is None or validate(pid, valid[0])):
                candidates[pid] = valid[0]['id']
        if len(candidates) != len(self.targets) or len(set(candidates.values())) != len(candidates) or not candidates:
            candidates = None
        self.count = self.count + 1 if candidates and candidates == self.previous else int(bool(candidates))
        self.previous = candidates
        if self.count >= FRAMES:
            self.accepted = candidates
            report(self.folder, 'ready', '固定背景及历史目标已复核，沿用原零点')
            return candidates
        if time.monotonic() - self.started > 30:
            raise ValueError('历史目标未能唯一、连续匹配，请检查遮挡和目标身份')
        return None


def allow_measurements(session, guard, targets, dets, owner_key, *, loaded=False, validate=None):
    if not guard:
        return True
    folder = session.init_dir.parents[3]
    if (folder / TERMINAL).exists():
        return False
    roi = guard.get('measurement_roi', guard['roi'])
    try:
        if not guard['restore']:
            if roi is not None:
                check_roi_targets(roi, dets)
            return True
        if not loaded:
            raise ValueError('历史基准未加载，禁止创建替代零点')
        review = getattr(session, 'live_target_review', None)
        if review is None:
            review = session.live_target_review = TargetReview(session.cam['task'], folder, targets, roi)
        if review.accepted is not None:
            return True
        accepted = review.observe(dets, validate)
        if accepted is None:
            return False
        for pid, raw_id in accepted.items():
            targets[pid][owner_key] = raw_id
        return True
    except ValueError as exc:
        report(folder, 'blocked', str(exc))
        return False
