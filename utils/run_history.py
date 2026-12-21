"""Read append-only managed results in recorder order, isolated by run."""
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

from utils.managed_db import connection


@dataclass(frozen=True)
class MarkerHistory:
    samples: tuple
    spectra: tuple
    end: float | None
    initial: tuple


class RunHistory:
    def __init__(self, path):
        self.path = path
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        self.first_samples = OrderedDict()

    def _rows(self, db, run, kind, bounds=None):
        # A recorder only appends. Check the indexed last ID even on cache hits;
        # never serve a cached response if the database is unavailable.
        query = ' FROM results WHERE run=? AND kind=?'
        args = (run, kind)
        if bounds is not None:
            query += ' AND ts BETWEEN ? AND ?'
            args += bounds
        last = db.execute('SELECT max(id)' + query, args).fetchone()[0]
        if last is None:
            return ()
        key = (run, kind, bounds)
        with self.lock:
            hit = self.cache.get(key)
            if hit and hit[0] == last:
                self.cache.move_to_end(key)
                return hit[1]
        rows = []
        for ts, payload in db.execute('SELECT ts,payload' + query + ' ORDER BY id', args):
            data = json.loads(payload)
            data.setdefault('ts', ts)
            if kind == 'displacement':
                data = {k: data.get(k) for k in ('ts', 'pid', 'cum_dx_mm', 'cum_dy_mm',
                        'mm_per_px', 'frame_id', 'raw_track_id', 'continuous', 'source', 'measurement_valid')}
            rows.append(data)
        result = tuple(rows)
        with self.lock:
            self.cache[key] = last, result
            self.cache.move_to_end(key)
            if len(self.cache) > 24:
                self.cache.popitem(last=False)
        return result

    def pole(self, run):
        with connection(self.path) as db:
            if db.postgres:
                db.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
            return self._rows(db, run, 'measurement')

    def marker(self, run, window, t=None, flush=False, include_initial=False):
        with connection(self.path) as db:
            if db.postgres:
                db.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
            end, = db.execute("SELECT max(ts) FROM results WHERE run=? AND kind='displacement'",
                                    (run,)).fetchone()
            spectra = self._rows(db, run, 'spectrum')
            if end is None:
                return MarkerHistory((), spectra, None, ())
            cur = end if t is None or flush else max(0., min(t, end))
            # Curve: current window. FFT: previous complete window (or EOF tail).
            k = math.floor(cur / window)
            bounds = ((k - 1) * window - 1e-9, (k + 1) * window + 1e-9)
            samples = self._rows(db, run, 'displacement', bounds)
            initial = ()
            if include_initial:
                # Targets may start at different times. Load the union of their first windows.
                starts = self._starts(db, run)
                ranges = []
                for first in sorted(set(starts.values())):
                    if ranges and first <= ranges[-1][1]:
                        ranges[-1] = (ranges[-1][0], first + window)
                    else:
                        ranges.append((first, first + window))
                initial = tuple(row for interval in ranges
                                for row in self._rows(db, run, 'displacement', interval)
                                if str(row['pid']) in starts and row['ts'] <= starts[str(row['pid'])] + window)
            return MarkerHistory(samples, spectra, end, initial)

    def _starts(self, db, run):
        # Avoid parsing the entire displacement history at each dashboard poll.
        where = " FROM results WHERE run=? AND kind='displacement'"
        last = db.execute('SELECT max(id)' + where, (run,)).fetchone()[0]
        with self.lock:
            previous, starts = self.first_samples.get(run, (0, {}))
            if previous == last:
                self.first_samples.move_to_end(run)
                return starts
        if previous > last:
            previous, starts = 0, {}
        starts = starts.copy()
        pid = "payload::json->>'pid'" if db.postgres else "json_extract(payload, '$.pid')"
        for key, ts in db.execute(f'SELECT {pid},min(ts)' + where + ' AND id>? GROUP BY 1', (run, previous)):
            if key is not None and ts is not None:
                starts[str(key)] = min(starts.get(str(key), ts), ts)
        with self.lock:
            self.first_samples[run] = last, starts
            self.first_samples.move_to_end(run)
            if len(self.first_samples) > 24:
                self.first_samples.popitem(last=False)
        return starts
