"""Single-host PostgreSQL command queue; only the resident node consumes it."""
import json
import re
import time
import uuid

from .managed_db import connection

LOCAL_NODE = 'local-postgres'

SCHEMA = '''
CREATE TABLE IF NOT EXISTS node_commands(
    command_id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id),
    target TEXT NOT NULL, action TEXT NOT NULL, message TEXT NOT NULL,
    expires REAL NOT NULL, phase TEXT NOT NULL, UNIQUE(run,action)
);
CREATE INDEX IF NOT EXISTS command_delivery ON node_commands(target,phase,expires);
'''


def enqueue(db, destination, run, version, action):
    if not re.fullmatch('[0-9a-f]{32}', run) or action not in ('start', 'stop'):
        raise ValueError('invalid command')
    ident = uuid.uuid4().hex
    expires = time.time() + 90
    # Keep the existing schema compatible with installed databases.
    message = json.dumps(dict(type={'start': 'StartTask', 'stop': 'StopTask'}[action],
                              config_version=version))
    db.execute("""INSERT INTO node_commands VALUES(?,?,?,?,?,?, 'pending')
        ON CONFLICT(run,action) DO UPDATE SET command_id=excluded.command_id,
            message=excluded.message,expires=excluded.expires,phase='pending'
        WHERE node_commands.phase='expired' AND node_commands.action='stop'
          AND node_commands.target=excluded.target""",
        (ident, run, destination, action, message, expires))


class Dispatcher:
    def __init__(self, service, destination, *, not_before=None, launch=None):
        self.service = service
        self.destination = destination
        self.not_before = not_before
        self.launch = launch

    def connect(self):
        return connection(self.service.db, require_postgres=True)

    def pending(self, *, expired_only=False):
        with self.connect() as db:
            return db.execute("""SELECT command_id,run FROM node_commands
                WHERE target=? AND phase='pending' AND (NOT ? OR expires<=?)
                ORDER BY expires,command_id LIMIT 100""",
                (self.destination, expired_only, time.time())).fetchall()

    def process(self, command_id, rid, *, expire_only=False):
        with self.connect() as db:
            db.lock_write('claim:' + rid)
            row = db.execute("""SELECT * FROM node_commands WHERE command_id=? AND run=?
                AND target=? AND phase='pending'""", (command_id, rid, self.destination)).fetchone()
            if not row:
                return
            now = time.time()
            run = db.execute('SELECT * FROM runs WHERE id=?', (rid,)).fetchone()
            if row['expires'] <= now:
                phase = 'expired'
                if row['action'] == 'start':
                    db.execute("""UPDATE runs SET status='failed',ended=?,note='算法未及时领取启动指令'
                        WHERE id=? AND status='starting' AND pid IS NULL""", (now, rid))
                else:
                    db.execute("""UPDATE runs SET status=CASE WHEN pid IS NULL THEN 'starting' ELSE 'running' END
                        WHERE id=? AND status='stopping' AND ended IS NULL""", (rid,))
            elif expire_only:
                return
            elif row['action'] == 'start' and run['status'] == 'starting' and not run['pid']:
                if self.not_before is None:
                    raise RuntimeError('Only the resident algorithm may launch tasks')
                if run['started'] < self.not_before:
                    db.execute("UPDATE runs SET status='failed',ended=?,note='算法服务已重启，请重新提交任务' WHERE id=?", (now, rid))
                    phase = 'superseded'
                else:
                    phase = self._start(db, rid, run)
            elif row['action'] == 'stop' and run['ended'] is None:
                (self.service.home / rid / 'STOP').touch()
                phase = 'accepted'
            else:
                phase = 'superseded'
            db.execute('UPDATE node_commands SET phase=? WHERE command_id=?', (phase, command_id))
            return phase

    def poll(self, *, expire_only=False):
        for ident, rid in self.pending(expired_only=expire_only):
            self.process(ident, rid, expire_only=expire_only)

    def expire_unclaimed(self):
        with self.connect() as db:
            rows = db.execute("""SELECT c.command_id,c.run FROM node_commands c JOIN runs r ON r.id=c.run
                WHERE c.target=? AND c.action='start' AND c.phase='accepted' AND c.expires<?
                AND r.ended IS NULL AND r.pid IS NULL LIMIT 100""",
                (self.destination, time.time()-120)).fetchall()
        for ident, rid in rows:
            with self.connect() as db:
                db.lock_write('claim:' + rid)
                failed = db.execute("""UPDATE runs SET status='failed',ended=?,note='算法进程未在期限内登记'
                    WHERE id=? AND ended IS NULL AND pid IS NULL AND EXISTS
                    (SELECT 1 FROM node_commands WHERE command_id=? AND phase='accepted')""",
                    (time.time(), rid, ident)).rowcount
                if failed:
                    db.execute("UPDATE node_commands SET phase='failed' WHERE command_id=?", (ident,))

    def expire_loop(self, stop):
        while not stop.wait(3):
            try:
                self.poll(expire_only=True)
                self.expire_unclaimed()
            except Exception as exc:
                print(f'[command-expiry] {type(exc).__name__}', flush=True)

    def _start(self, db, rid, run):
        try:
            cfg = db.execute('SELECT config FROM routes WHERE id=? AND version=?',
                             (run['route'], run['version'])).fetchone()[0]
            source = self.service.source(json.loads(cfg))
            if self.launch:
                self.launch(rid, source, run['task'])
            else:
                self.service.launch(rid, source)
            return 'accepted'
        except (OSError, ValueError) as exc:
            db.execute("UPDATE runs SET status='failed',ended=?,note=? WHERE id=?",
                       (time.time(), '算法任务启动失败（' + type(exc).__name__ + '）', rid))
            return 'failed'
