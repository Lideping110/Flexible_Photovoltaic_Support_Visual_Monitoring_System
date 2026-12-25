"""Restore managed measurements by target identity without resetting the zero point."""
import json
import time

from .persist import atomic_write_json
from pathlib import Path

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
        state = raw if isinstance(raw, dict) else json.loads(raw)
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


def require_saved_state(session, saved):
    """Fail before ensure_init can silently create a new zero in a restore-only run."""
    if not session.restore_only:
        return
    try:
        saved_targets(saved, session.cam_id, session.cam['task'])
    except ValueError as exc:
        detail = '底库缺失或尚未完整建立，已停止分析，禁止自动初始化'
        report(session.init_dir.parents[3], 'blocked', detail)
        raise ValueError(detail) from exc


class TargetReview:
    """Confirm unambiguous, stable one-to-one identities before any result is emitted."""
    def __init__(self, task, folder, targets):
        self.task = task
        self.folder = folder
        self.targets = targets
        self.started = time.monotonic()
        self.previous = None
        self.count = 0
        self.accepted = None

    def observe(self, dets, validate=None):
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
            report(self.folder, 'ready', '历史目标已复核，沿用原零点')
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
    try:
        if not guard['restore'] and not session.restore_only:
            return True
        if not loaded:
            raise ValueError('历史基准未加载，禁止创建替代零点')
        review = getattr(session, 'live_target_review', None)
        if review is None:
            review = session.live_target_review = TargetReview(session.cam['task'], folder, targets)
        if review.accepted is not None:
            return True
        accepted = review.observe(dets, validate)
        if accepted is None:
            return False
        for pid, raw_id in accepted.items():
            targets[pid][owner_key] = raw_id
        if getattr(session, 'guard', None) is not None:
            session.guard.owners = dict(accepted)  # Already confirmed for FRAMES, not twice.
        return True
    except ValueError as exc:
        report(folder, 'blocked', str(exc))
        return False
