"""Database outbox for managed jobs; recover already-committed observations with -m."""
import argparse
import json
import math
import re
import time
from pathlib import Path

import cv2
import yaml

from .common import jsonable, log
from .alarm_actions import SCHEMA as ACTION_SCHEMA
from .managed_db import Database, postgres_enabled


EVALUABLE = {'measurement', 'window'}
CONTROL = {'frame_snapshot', 'camera_done', 'camera_inference_done', 'spectrum_done'}
POLE_FIELDS = (('delta_lr_deg', 'left_right_deg', '左右倾角'),
               ('delta_fb_deg', 'front_back_deg', '前后倾角'),
               ('delta_total_deg', 'total_deg', '总倾角'))
MARKER_FIELDS = (('amplitude_mm', 'amplitude_mm', '振幅'),
                 ('deflection_mm', 'deflection_mm', '挠度'))
SCHEMA = ACTION_SCHEMA + """
CREATE TABLE IF NOT EXISTS upload_cursor (
    run TEXT PRIMARY KEY REFERENCES runs(id),
    stream TEXT NOT NULL, last_seq BIGINT NOT NULL
);
CREATE TABLE IF NOT EXISTS managed_alarm_jobs (
    result_id INTEGER PRIMARY KEY REFERENCES results(id),
    run TEXT NOT NULL REFERENCES runs(id),
    kind TEXT NOT NULL CHECK (kind IN ('measurement', 'window')),
    camera TEXT NOT NULL, subject TEXT NOT NULL, seq INTEGER NOT NULL,
    processed_at REAL, alarm_id INTEGER UNIQUE REFERENCES results(id),
    UNIQUE (run, kind, camera, subject, seq)
);
CREATE INDEX IF NOT EXISTS managed_alarm_pending
    ON managed_alarm_jobs(run, result_id) WHERE processed_at IS NULL;
CREATE TABLE IF NOT EXISTS current_snapshots (
    run TEXT PRIMARY KEY REFERENCES runs(id),
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS managed_alarm_active (
    run TEXT NOT NULL REFERENCES runs(id),
    camera TEXT NOT NULL, subject TEXT NOT NULL, metric TEXT NOT NULL,
    PRIMARY KEY (run, camera, subject, metric)
);
"""


def candidate(output, name, frame):
    directory = Path(output) / 'candidates'
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_jpeg(directory / name, frame)


def _atomic_jpeg(path, frame):
    temp = path.with_suffix('.tmp.jpg')
    try:
        if not cv2.imwrite(str(temp), frame):
            raise OSError(f'无法保存图片：{path.name}')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class ResultStore:
    def __init__(self, output, rid, *, upload=False):
        self.out = Path(output)
        self.rid = rid
        self.cfg = yaml.safe_load((self.out.parent / 'config.yaml').read_text('utf8'))
        self.pending = []
        self.last_write = time.monotonic()
        self.db = Database(self.out.parent.parent / 'monitoring.sqlite3', named=upload, require_postgres=upload)
        try:
            if not self.db.postgres:
                self.db.schema(SCHEMA)
        except BaseException:
            self.db.close()
            raise

    def add(self, msg):
        kind = msg['kind']
        if kind in ('camera_done', 'spectrum_done') and msg.get('analysis_elapsed_s') is not None:
            # 只存最终耗时，随本次运行一起落库、补传和清除，不作测量或判警。
            kind = 'analysis_timing'
            msg = {'data': {'elapsed_s': msg['analysis_elapsed_s']}}
        elif kind in CONTROL:
            self.tick()
            return
        data = jsonable(msg if kind == 'event' else msg['data'])
        identity = None
        count_event = kind == 'event' and data.get('event') in ('pole_count_alarm', 'marker_count_alarm')
        if count_event or kind in EVALUABLE:
            seq = data['window' if kind == 'window' else 'frame_id']
            subject = 'COUNT_' + data['id'] if count_event else data['pid']
            # Must also be safe to use in the existing candidate filename convention.
            if type(seq) is not int or seq < 0 or not re.fullmatch(r'[a-zA-Z0-9_-]+', subject):
                raise ValueError('无效的判警结果帧号或目标编号')
            identity = (str(msg['cam_id']), subject, seq)
        self.pending.append((kind, msg.get('ts'), json.dumps(data, ensure_ascii=False, sort_keys=True), identity))
        if kind in EVALUABLE or kind == 'event' or len(self.pending) >= 64:
            self.flush()
        else:
            self.tick()

    def snapshot(self, payload):
        # Don't show readings that haven't reached the result table yet.
        self.flush()
        with self.db.transaction():
            self.db.execute('''INSERT INTO current_snapshots(run,payload) VALUES(?,?)
                ON CONFLICT(run) DO UPDATE SET payload=excluded.payload''',
                (self.rid, json.dumps(payload, ensure_ascii=False)))

    def tick(self):
        if self.pending and time.monotonic() - self.last_write >= 0.5:
            self.flush()

    def flush(self):
        if self.pending:
            self.write_rows(self.pending)
            self.pending.clear()
            self.last_write = time.monotonic()
        return self.replay()

    def write_rows(self, rows):
        with self.db.transaction():
            self.db.lock_write('result:' + self.rid)
            for kind, ts, payload, identity in rows:
                # Count events stay events, not synthetic pole measurements. Use the
                # existing frame-job lane for evidence, retries and processed_at.
                job_kind = 'measurement' if kind == 'event' else kind
                if identity is not None:
                    existing = self.db.execute('''SELECT r.ts,r.payload FROM managed_alarm_jobs j
                        JOIN results r ON r.id=j.result_id
                        WHERE j.run=? AND j.kind=? AND j.camera=? AND j.subject=? AND j.seq=?''',
                        (self.rid, job_kind, *identity)).fetchone()
                    if existing is not None:
                        if existing != (ts, payload):
                            raise ValueError('同一判警结果编号收到不同观测内容')
                        continue
                cur = self.db.execute('INSERT INTO results(run,kind,ts,payload) VALUES(?,?,?,?) RETURNING id',
                                      (self.rid, kind, ts, payload))
                # SQLite requires RETURNING to be consumed even for non-alarm rows.
                result_id = cur.fetchone()[0]
                if identity is not None:
                    self.db.execute('''INSERT INTO managed_alarm_jobs(result_id,run,kind,camera,subject,seq)
                        VALUES(?,?,?,?,?,?)''', (result_id, self.rid, job_kind, *identity))

    def replay(self):
        """One short transaction per observation, serialized even with two recovery callers."""
        processed = 0
        while True:
            # Avoid taking a write lock on the common empty/no-op path.
            if not self.db.execute('''SELECT 1 FROM managed_alarm_jobs
                WHERE run=? AND processed_at IS NULL LIMIT 1''', (self.rid,)).fetchone():
                return processed
            with self.db.transaction():
                self.db.lock_write('result:' + self.rid)
                job = self.db.execute('''SELECT j.result_id,j.kind,j.camera,j.subject,j.seq,r.ts,r.payload
                    FROM managed_alarm_jobs j JOIN results r ON j.result_id=r.id
                    WHERE j.run=? AND j.processed_at IS NULL ORDER BY j.result_id LIMIT 1''',
                    (self.rid,)).fetchone()
                if job is None:
                    return processed
                pk, kind, camera, pid, seq, ts, payload = job
                data = json.loads(payload)
                integrity = data.get('event') in ('pole_count_alarm', 'marker_count_alarm')
                if integrity:
                    hits = [dict(metric='target_count', label='数量或身份异常', value=data['detected'],
                                 limit=data['expected'], initial=data['initial'], detail=data['detail'])]
                else:
                    hits = self._evaluate(kind, camera, pid, data)
                name = f"{'p' if kind == 'measurement' else 'w'}{seq}_{pid}.jpg"
                path = self.out / 'candidates' / name
                alarm_id = None
                if hits:
                    saved, reason = self._evidence(pk, path, kind, pid, data, hits)
                    event = dict(pid='全画面' if integrity else pid, ts=ts, measurement_id=pk, hits=hits, image=saved,
                                 evidence_state='ready' if saved else 'missing', evidence_reason=reason,
                                 t0=data.get('t0'), t1=data.get('t1'))
                    cur = self.db.execute('INSERT INTO results(run,kind,ts,payload) VALUES(?,?,?,?) RETURNING id',
                                          (self.rid, 'alarm', ts, json.dumps(event, ensure_ascii=False)))
                    alarm_id = cur.fetchone()[0]
                self.db.execute('UPDATE managed_alarm_jobs SET processed_at=?,alarm_id=? WHERE result_id=?',
                                (time.time(), alarm_id, pk))
            # Do not dispose of the only source image before the database commits.
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                log('recorder', f'待清理候选图 {name}: {exc}')
            processed += 1

    def _evaluate(self, kind, camera, pid, data):
        pole = kind == 'measurement'
        valid = data.get('status') not in ('INVALID', 'MISSING') if pole else data.get('valid') is True
        if not valid:
            return []
        rule = self.cfg['pole' if pole else 'marker']['alarm']
        hits = []
        for metric, key, label in POLE_FIELDS if pole else MARKER_FIELDS:
            value = data.get(metric)
            if type(value) not in (int, float) or not math.isfinite(value) or rule[key] <= 0:
                continue
            state_key = (self.rid, camera, pid, metric)
            if abs(value) < rule[key]:
                self.db.execute('DELETE FROM managed_alarm_active WHERE run=? AND camera=? AND subject=? AND metric=?',
                                state_key)
            else:
                cur = self.db.execute('INSERT INTO managed_alarm_active VALUES(?,?,?,?) ON CONFLICT DO NOTHING', state_key)
                if cur.rowcount:
                    hits.append(dict(label=label, metric=metric, value=value, limit=rule[key]))
        return hits

    def _evidence(self, pk, path, kind, pid, data, hits):
        if not path.is_file():
            return None, 'candidate_missing'
        frame = cv2.imread(str(path))
        if frame is None:
            return None, 'candidate_unreadable'
        if kind == 'measurement' and data.get('box'):
            x, y, u, v = map(int, data['box'])
            cv2.rectangle(frame, (x, y), (u, v), (0, 100, 255), 3)
        for i, hit in enumerate(hits):
            if hit['metric'] == 'target_count':
                text = f"Targets: {hit['value']}  expected: {hit['limit']}  initial: {hit['initial']}"
            else:
                text = f"{pid}  {hit['metric']}  {hit['value']:.3f} / {hit['limit']}"
            cv2.putText(frame, text, (20, 45 + 40*i), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 6)
            cv2.putText(frame, text, (20, 45 + 40*i), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 220, 255), 2)
        evidence = self.out / 'evidence'
        evidence.mkdir(exist_ok=True)
        # Same ID on retry, even if the process died after the file rename but before commit.
        name = f'{pk}_{path.name}'
        _atomic_jpeg(evidence / name, frame)
        return name, None

    def close(self):
        try:
            self.flush()
        finally:
            self.db.close()


def main():
    parser = argparse.ArgumentParser(description='补判已入库的受管分析结果，不启动算法或外发')
    parser.add_argument('--state', type=Path, default=Path('local_state/monitoring'))
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    output = args.state / args.run / 'output'
    if not re.fullmatch(r'[0-9a-f]{32}', args.run) or not output.is_dir() or (not postgres_enabled(args.state / 'monitoring.sqlite3') and not (args.state / 'monitoring.sqlite3').is_file()):
        parser.error('必须提供已有受管任务的运行编号及状态目录')
    store = ResultStore(output, args.run)
    try:
        if not store.db.execute('SELECT 1 FROM runs WHERE id=?', (args.run,)).fetchone():
            parser.error('当前数据库中不存在该运行编号')
        count = store.replay()
    finally:
        store.db.close()
    print(f'补判完成：{count} 条')


if __name__ == '__main__':
    main()
