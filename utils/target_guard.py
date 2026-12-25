"""Per-camera integrity checks. Never derive a new inventory from a partial frame."""
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from .common import log, put_blocking
from .live_baseline import FRAMES


def geometry(box):
    b = np.asarray(box, dtype=float)
    return (b[:2]+b[2:])/2, b[2:]-b[:2]


def layout(task, count, spans):
    if count is None:
        return []
    if type(count) is not int or count < 1:
        raise ValueError('预期目标数量必须为正整数')
    if task == 'pole':
        return []
    names = {f'M{i+1}' for i in range(count)}
    pairs = [(s['low'], s['high']) for s in spans if {s['low'], s['high']} & names]
    ids = [pid for pair in pairs for pid in pair]
    if set(ids) != names or len(ids) != count:
        raise ValueError('预期靶标必须由跨映射完整覆盖且不重复（从 M1 连续编号）')
    return pairs


class TargetGuard:
    def __init__(self, cam, spans=()):
        self.task = cam['task']
        self.marker = self.task == 'marker'
        self.expected = cam.get('expected_count')
        self.spans = spans
        self.reference = {}
        self.last = {}
        self.pending = {}
        self.owners = {}
        self.previous = None
        self.streak = 0
        self.active = None
        self.initialization_reported = False
        self.pairs = []
        self.blocked = ''

    def topology(self, boxes, reference=None):
        bad = set()
        for low, high in self.pairs:
            if low not in boxes or high not in boxes:
                continue
            a, b = boxes[low], boxes[high]
            delta = b[0]-a[0]
            # Image y increases downwards. Do not infer sides from a missing neighbour.
            if delta[1] >= 0 or abs(delta[0]) < max(a[1][0], b[1][0]):
                bad.update((low, high))
            elif reference:
                base = reference[high][0]-reference[low][0]
                if np.linalg.norm(delta-base) > .25*np.linalg.norm(base):
                    bad.update((low, high))
        return bad

    def initialize(self, dets, raw, verify=None):
        self.blocked = ''
        if not self.expected:
            self.blocked = '未配置预期数量，禁止首次建库'
        elif raw != self.expected or len(dets) != raw or len({d['id'] for d in dets}) != raw:
            if raw == self.expected:
                self.blocked = '初始跟踪身份缺失或重复'
            self.streak = 0
            self.previous = None
            return False
        else:
            self.pairs = layout(self.task, self.expected, self.spans)
            ordered = sorted(dets, key=lambda d: sum(d['box'][::2]))
            prefix = 'M' if self.marker else 'P'
            boxes = {f'{prefix}{i+1}': geometry(d['box']) for i, d in enumerate(ordered)}
            ids = tuple(d['id'] for d in ordered)
            if self.topology(boxes) or any(np.any(size <= 0) or not np.isfinite([c, size]).all()
                                           for c, size in boxes.values()):
                self.blocked = '初始高低侧或目标尺寸异常'
            elif any(b[0][0]-a[0][0] < .5*min(a[1][0], b[1][0])
                     for a, b in zip(boxes.values(), list(boxes.values())[1:])):
                self.blocked = '初始目标重叠，身份不唯一'
            elif verify and not all(verify(pid, d) for pid, d in zip(boxes, ordered)):
                self.blocked = '初始目标特征无法可靠定位'
            else:
                stable = self.previous and ids == self.previous[0] and all(
                    np.linalg.norm(c-self.previous[1][p][0]) <= max(3., .5*min(size)) and
                    np.all(np.abs(size/self.previous[1][p][1]-1) <= .35)
                    for p, (c, size) in boxes.items())
                self.streak = self.streak+1 if stable else 1
                if not stable:
                    self.previous = (ids, boxes)
                return self.streak >= FRAMES
        self.streak = 0
        return False

    def bind(self, targets, restored):
        self.expected = self.expected or len(targets)
        self.blocked = ''
        if not self.expected or len(targets) != self.expected:
            self.blocked = '历史基准数量与预期不符，禁止替换原零点'
            return
        try:
            self.pairs = layout(self.task, self.expected, self.spans)
        except ValueError as exc:
            self.blocked = str(exc)
            return
        ref = {p: geometry(t['box']) for p, t in targets.items()}
        if (any(np.any(s <= 0) or not np.isfinite([c,s]).all() for c,s in ref.values()) or
                (self.marker and set(ref) != {p for pair in self.pairs for p in pair}) or self.topology(ref)):
            self.blocked = '基准身份或高低侧位置异常'
            return
        self.reference = ref
        self.last = {p: c for p, (c, _) in ref.items()}
        if not restored:
            self.owners = dict(zip(ref, self.previous[0]))

    def select(self, dets, verify=None):
        # Gate before assign(): a rejected ID must never move an anchor or an ECC reference.
        geo = [geometry(d['box']) for d in dets]
        candidates = {}
        for pid, (center, size) in self.reference.items():
            limit = np.array([1.25, 2.5]) if self.marker else np.array([.8, .25])
            matches = [i for i, (c, s) in enumerate(geo) if np.all(np.abs(c-center) <= size*limit)
                       and np.all((s >= .6*size) & (s <= 1.6*size))]
            if len(matches) == 1:
                candidates[pid] = matches[0]
        unique = {pid: i for pid, i in candidates.items() if list(candidates.values()).count(i) == 1}
        bad = self.topology({p: geo[i] for p, i in unique.items()}, self.reference)
        reverse = {v: p for p, v in self.owners.items()}
        ids = [d['id'] for d in dets]
        accepted = {}
        for pid, (_, size) in self.reference.items():
            i = unique.get(pid)
            if (i is None or pid in bad or ids.count(ids[i]) != 1 or reverse.get(ids[i], pid) != pid):
                self.pending.pop(pid, None)
                self.owners.pop(pid, None)
                continue
            raw = ids[i]
            center = geo[i][0]
            jump = np.linalg.norm(center-self.last[pid]) > max(5., min(size)*.8)
            if self.owners.get(pid) != raw or jump:
                self.owners.pop(pid, None)
                if verify and not verify(pid, dets[i]):
                    self.pending.pop(pid, None)
                    continue
                old, count, prev = self.pending.get(pid, (None, 0, center))
                count = count+1 if raw == old and np.linalg.norm(center-prev) <= max(5., min(size)*.8) else 1
                self.pending[pid] = (raw, count, center)
                if count < FRAMES:
                    continue
            self.pending.pop(pid, None)
            self.owners[pid] = raw
            self.last[pid] = center
            accepted[raw] = pid
        return accepted

    @staticmethod
    def _evidence_frame(frame, boxes, masks=None):
        """Use the same raw detector output as the count, before identity/mask gates."""
        if boxes is None or not len(boxes):
            return frame
        annotated = frame.copy()
        height, width = annotated.shape[:2]
        color = (0, 220, 255)
        if masks is not None:
            from pole_tilt_monitor.vision import draw_axis, evidence_axis
            masks = masks.cpu().numpy().data
        for index, box in enumerate(boxes.cpu().numpy().xyxy, 1):
            if not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = np.rint(np.clip(box, 0, [width-1, height-1, width-1, height-1])).astype(int)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            if masks is not None and index <= len(masks):
                mask = (masks[index-1] > .5).astype(np.uint8)
                if mask.shape != (height, width):
                    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                axis = evidence_axis(mask)
                if axis is not None:
                    draw_axis(annotated, axis)
            cv2.putText(annotated, f'DET {index}', (x1, max(16, y1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return annotated

    def report(self, session, runtime, msg, frame, result, initial, missing=()):
        boxes = None if result is None else result.boxes
        raw = None if result is None else (0 if boxes is None else len(boxes))
        reason = self.blocked
        if raw is None:
            reason = '推理无结果，检测数量未知'
        elif raw == 0:
            reason = '未检测到目标' + ('；'+reason if reason else '')
        elif not reason and raw != self.expected:
            reason = '目标缺少' if raw < self.expected else '目标多出'
        elif not reason and missing:
            reason = '目标身份待复核：' + '、'.join(sorted(missing))
        if not reason:
            self.active = None
            return
        # One incident for the whole initial wait, independent of count/reason changes.
        initializing = not session.init_done or bool(self.blocked and not self.reference)
        if initializing and self.initialization_reported:
            return
        key = reason.split('：')[0]
        if not initializing and self.active == key:
            return
        title = '靶标' if self.marker else '立柱'
        show = lambda n: '未确定' if n is None else str(n)
        detail = f'{title}：{reason}；预期 {show(self.expected)}，初始 {show(initial)}，当前 {show(raw)}'
        uid = uuid4().hex
        managed = runtime.get('managed_run')
        folder = Path(runtime['output_dir']) / ('candidates' if managed else 'alarms/targets')
        fid = int(msg['frame_id'])
        pid = 'COUNT_' + uid
        name = f'p{fid}_{pid}.jpg' if managed else uid+'.jpg'
        snapshot = None
        try:
            folder.mkdir(parents=True, exist_ok=True)
            masks = getattr(result, 'masks', None) if not self.marker else None
            if not cv2.imwrite(str(folder/name), self._evidence_frame(frame, boxes, masks)):
                raise OSError('截图写入失败')
            if not managed:
                snapshot = 'output/alarms/targets/'+name
        except (OSError, cv2.error) as exc:
            log(session.tag, f'目标异常证据图保存失败：{exc}')
        event = dict(kind='event', event=self.task+'_count_alarm', branch=self.task, id=uid,
                     cam_id=session.cam_id, ts=float(msg['ts']), frame_id=fid, pid='全画面',
                     expected=self.expected, initial=initial, detected=raw, detail=detail, snapshot=snapshot)
        log(session.tag, f'{session.cam_id} {detail}')
        if not put_blocking(session.result_q, event):
            raise RuntimeError('目标报警入队失败')
        self.active = key
        if initializing:
            self.initialization_reported = True


def inspect_frame(session, runtime, msg, frame, result, dets, spans=(), verify=None):
    guard = getattr(session, 'guard', None)
    if guard is None:
        session.guard = guard = TargetGuard(session.cam, spans)
        session.handle_init([], msg['ts'])  # Restore before considering any new zero.
        if session.init_done:
            guard.bind(session.registry.targets if guard.marker else session.anchors.anchors, True)
    raw = None if result is None else (0 if result.boxes is None else len(result.boxes))
    targets = session.registry.targets if guard.marker else session.anchors.anchors
    if not session.init_done:
        if msg.get('tracking_discontinuity'):
            guard.streak = 0
            guard.previous = None
        if not guard.initialize(dets, raw, verify):
            guard.report(session, runtime, msg, frame, result, None)
            return False
        session.handle_init(dets, msg['ts'])
        guard.bind(targets, False)
    if msg.get('tracking_discontinuity'):
        guard.owners.clear()
        guard.pending.clear()
    if raw != guard.expected or guard.blocked:
        guard.report(session, runtime, msg, frame, result, len(targets))
    return bool(guard.reference)


def safe_mapping(session, runtime, msg, frame, result, dets, verify=None):
    guard = session.guard
    prior = dict(guard.owners)
    mapping = guard.select(dets, verify)
    registry = session.registry if guard.marker else session.anchors
    targets = registry.targets if guard.marker else registry.anchors
    key = 'raw_id' if guard.marker else 'owner'
    for pid, target in targets.items():
        target[key] = guard.owners.get(pid)
    raw = None if result is None else (0 if result.boxes is None else len(result.boxes))
    if raw == guard.expected:
        missing = set(targets)-set(mapping.values())
        # A correctly placed candidate in its three-frame confirmation period is not a new fault.
        if not missing or missing - guard.pending.keys() or missing.intersection(prior):
            guard.report(session, runtime, msg, frame, result, len(targets), missing)
    return registry.assign([d for d in dets if d['id'] in mapping], msg['ts'])
