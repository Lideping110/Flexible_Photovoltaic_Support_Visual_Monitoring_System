import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import dashboard
from route_service import SCHEMA
from utils.run_history import RunHistory


class HistoryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop('PV_POSTGRES_DSN', None)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = self.root / 'test.sqlite3'
        self.db = sqlite3.connect(path)
        self.addCleanup(self.db.close)
        self.db.executescript(SCHEMA)
        self.history = RunHistory(path)
        self.job = dict(id='active', task='marker', snapshot={}, status='running',
                        config={'url': 'sample.mp4', 'marker': {'fft': {'window_s': 30}}})
        self.app = dashboard.Handler(self.root, None, 'cam', '', '', {'cam': {'branch': 'marker'}})
        self.app.routes = SimpleNamespace(history=self.history, home=self.root, latest=lambda: {'cam': self.job})

    def add(self, ts, pid='A', run='active', kind='displacement'):
        payload = dict(pid=pid, frame_id=ts, cum_dx_mm=4, cum_dy_mm=6, mm_per_px=2)
        with self.db:
            self.db.execute('INSERT INTO results(run,kind,ts,payload) VALUES(?,?,?,?)',
                            (run, kind, ts, json.dumps(payload)))

    def request(self, query=None, status='200 OK'):
        env = {'PATH_INFO': '/api/state' if query is None else '/api/marker_window', 'QUERY_STRING': query or ''}
        return json.loads(b''.join(self.app(env, lambda code, headers: self.assertEqual(code, status))))

    def test_first_windows_and_append(self):
        for t in (0, 30, 31, 100):
            self.add(t)
        self.add(120, run='other')
        def initial():
            return [r['ts'] for r in self.history.marker('active', 30, include_initial=True).initial]
        self.assertEqual(initial(), [0, 30])
        for t in (101, 131, 132):
            self.add(t, 'B')
        self.assertEqual(initial(), [0, 30, 101, 131])
        h = self.history.marker('active', 30, 30)
        self.assertEqual([r['ts'] for r in h.samples], [0, 30, 31])
        self.assertEqual(dashboard._managed_series(h.samples, True)[1]['A'][0][:3], (0, 2, 3))

    def test_pole_isolation(self):
        self.add(1, kind='measurement')
        self.add(2, run='other', kind='measurement')
        rows = self.history.pole('active')
        self.assertEqual([r['ts'] for r in dashboard._pole_timeline(self.root, rows)], [1])
        self.add(3, kind='measurement')
        self.assertEqual(len(self.history.pole('active')), 2)

    @patch('dashboard.media_gateway.registry', return_value={'cameras': []})
    @patch('dashboard._load_displacement_cached', side_effect=AssertionError('unexpected file read'))
    @patch('dashboard.load_spectrum_rows', side_effect=AssertionError('unexpected file read'))
    def test_managed_state_without_files(self, *_):
        self.assertEqual(self.request()['marker']['series'], {})
        self.add(1)
        self.assertIn('A', self.request()['marker']['series'])

    def test_run_guard_and_eof(self):
        self.add(1)
        self.add(33)
        self.request('cam=cam&run_id=old', '409 Conflict')
        self.request('cam=other&run_id=active', '409 Conflict')
        query = 'cam=cam&run_id=active&t=1&flush=1'
        self.assertEqual(self.request(query)['t'], 1)
        self.job['status'] = 'completed'
        self.assertEqual(self.request(query)['t'], 33)
        self.assertEqual(self.request('cam=cam&t=nan')['run_id'], 'active')
