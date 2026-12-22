"""Per-run durable delivery queue. Never open the pre-cutover monitoring database."""
import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

from .common import log
from .result_store import ResultStore

FILE = 'upload.sqlite3'


def open_queue(folder):
    q = sqlite3.connect(folder / FILE, timeout=10)
    try:
        q.executescript('''PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS origin(id INTEGER PRIMARY KEY, stream TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS queue(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL, payload TEXT NOT NULL, amount INTEGER NOT NULL);''')
        with q:
            q.execute('INSERT OR IGNORE INTO origin VALUES(1,?)', (uuid.uuid4().hex,))
        return q
    except BaseException:
        q.close()
        raise


def put(q, kind, data):
    with q:
        q.execute('INSERT INTO queue(kind,payload,amount) VALUES(?,?,?)',
                  (kind, json.dumps(data, ensure_ascii=False), len(data) if kind == 'rows' else 1))


def enqueue(folder, kind, data):
    with closing(open_queue(folder)) as q:
        put(q, kind, data)


def pending(folder):
    with closing(sqlite3.connect((folder / FILE).resolve().as_uri() + '?mode=ro', uri=True)) as q:
        return q.execute('SELECT coalesce(sum(amount),0) FROM queue').fetchone()[0]


def folders(home):
    return [p.parent for p in home.glob('*/' + FILE) if re.fullmatch('[0-9a-f]{32}', p.parent.name)]


def deliver(store, q, *, through=None, origin=None):
    """Commit cursor with rows. A lost acknowledgement only repeats the alarm check."""
    db, rid = store.db, store.rid
    stream = q.execute('SELECT stream FROM origin WHERE id=1').fetchone()[0]
    if origin is not None and stream != origin:
        return False
    with db.transaction():
        db.lock_write('result:' + rid)
        batch = q.execute('SELECT seq,kind,payload FROM queue WHERE seq<=? ORDER BY seq LIMIT 32',
                          (through if through is not None else 2**63 - 1,)).fetchall()
        if not batch:
            return False
        cursor = db.execute('SELECT stream,last_seq FROM upload_cursor WHERE run=?', (rid,)).fetchone()
        previous = cursor[1] if cursor else 0
        if db.execute('SELECT 1 FROM cleared_runs WHERE id=?', (rid,)).fetchone():
            # A stale uploader must not restore results intentionally removed by the operator.
            with q:
                q.execute('DELETE FROM queue WHERE seq<=?', (batch[-1][0],))
            return True
        if (cursor and cursor[0] != stream) or batch[0][0] > previous + 1:
            raise ValueError('upload sequence mismatch')
        for seq, kind, payload in batch:
            if seq <= previous:
                continue
            if seq != previous + 1:
                raise ValueError('missing upload batch')
            if kind == 'rows':
                store.write_rows(json.loads(payload))
            elif kind == 'snapshot':
                db.execute('''INSERT INTO current_snapshots(run,payload) VALUES(?,?)
                    ON CONFLICT(run) DO UPDATE SET payload=excluded.payload''', (rid, payload))
            elif kind == 'finish':
                from route_service import finish_run
                finish_run(db, store.out.parent, *json.loads(payload))
            else:
                raise ValueError('unknown upload type')
            previous = seq
        db.execute('''INSERT INTO upload_cursor(run,stream,last_seq) VALUES(?,?,?)
            ON CONFLICT(run) DO UPDATE SET last_seq=excluded.last_seq''', (rid, stream, previous))
    store.replay()
    with q:
        q.execute('DELETE FROM queue WHERE seq<=?', (batch[-1][0],))
    return True


def recover(folder, limit=None):
    try:
        if not pending(folder):
            return True
        store = ResultStore(folder / 'output', folder.name, upload=True)
        with closing(store.db), closing(open_queue(folder)) as q:
            while limit is None or limit > 0:
                if not deliver(store, q):
                    break
                if limit is not None:
                    limit -= 1
        return True
    except Exception as exc:
        log('upload', f'{folder.name}: 待补传 ({type(exc).__name__})')
        return False


def recovery_loop(home, stop):
    while not stop.is_set():
        for folder in folders(home):
            if stop.is_set():
                return
            recover(folder, 8)
        stop.wait(10)


class BufferedStore(ResultStore):
    """Use the recorder's normal validation/batching, but keep network IO off its thread."""
    def __init__(self, output, rid):
        self.out = Path(output)
        self.rid = rid
        if self.out.parent.name != rid:
            raise ValueError('invalid run folder')
        self.pending = []
        self.last_write = time.monotonic()
        self.q = open_queue(self.out.parent)
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._upload, daemon=True)
        self.worker.start()

    def _upload(self):
        interval = 0.5
        delay = interval
        while not self.stop.wait(delay):
            delay = interval if recover(self.out.parent, 8) else min(delay * 2, 30)

    def flush(self):
        if self.pending:
            put(self.q, 'rows', self.pending)
            self.pending.clear()
            self.last_write = time.monotonic()

    def snapshot(self, payload):
        self.flush()
        put(self.q, 'snapshot', payload)

    def close(self):
        try:
            self.flush()
        finally:
            self.q.close()
            self.stop.set()
            self.worker.join(timeout=6)
