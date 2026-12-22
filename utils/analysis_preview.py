"""One replaceable annotated JPEG per managed run, never an alarm evidence file."""
import time
from pathlib import Path

import cv2

from utils.common import log
from utils.result_store import _atomic_jpeg
from viz.render import _draw_marker, _draw_pole, _make_undistort


def render(frame, branch, records, frame_id):
    image = frame.copy()
    h, w = image.shape[:2]
    draw = _draw_pole if branch == 'pole' else _draw_marker
    for rec in records:
        if rec.get('detected', True) and rec.get('frame_id') == frame_id:
            draw(image, dict(rec, quality=rec.get('quality') or 0.), w, h)
    if w > 1440:
        image = cv2.resize(image, (1440, max(1, round(h*1440/w))), interpolation=cv2.INTER_AREA)
    for color, width in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
        cv2.putText(image, f'Frame {frame_id}', (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, color, width)
    return image


class AnalysisPreview:
    def __init__(self, output, branch):
        self.root = Path(output) / branch
        self.branch = branch
        self.next_update = {}
        self.last = {}

    def update(self, cid, frame, records, frame_id, final=False):
        now = time.monotonic()
        if not final and now < self.next_update.get(cid, 0):
            self.last[cid] = (frame, records, frame_id)
            return
        self.last.pop(cid, None)
        self.next_update[cid] = now + 0.8
        try:
            folder = self.root / cid
            folder.mkdir(parents=True, exist_ok=True)
            _atomic_jpeg(folder / 'analysis.jpg', render(frame, self.branch, records, frame_id))
        except Exception as exc:
            # A busy file or rendering failure must not interrupt measurement or alarm evaluation.
            log('preview', f'{cid} 预览暂不可用: {exc}')

    def finish(self):
        for cid, args in list(self.last.items()):
            self.update(cid, *args, final=True)


def replay_snapshot(job, source):
    """Render the last recorded observation for older file runs without analysis.jpg."""
    path = Path(source)
    if not path.is_file() or path.stat().st_mtime > job['started']:
        raise ValueError('原视频不存在或已更换')
    cfg, branch = job['config'], job['task']
    records = ((job['snapshot'] or {}).get('poles' if branch == 'pole' else 'targets') or {}).values()
    fid = max((r['frame_id'] for r in records if type(r.get('frame_id')) is int), default=-1)
    if fid < 0:
        raise ValueError('没有可回放的测量帧')
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if fid and not cap.set(cv2.CAP_PROP_POS_FRAMES, fid):
            raise ValueError('无法定位测量帧')
        ok, frame = cap.read()
        if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != fid+1:
            raise ValueError('无法读取测量帧')
    finally:
        cap.release()
    if branch == 'pole' and cfg.get('undistort'):
        correct = _make_undistort(cfg['calibration'])
        if correct:
            frame = correct(frame)
    ok, jpg = cv2.imencode('.jpg', render(frame, branch, records, fid))
    if not ok:
        raise ValueError('测量帧编码失败')
    return jpg.tobytes()
