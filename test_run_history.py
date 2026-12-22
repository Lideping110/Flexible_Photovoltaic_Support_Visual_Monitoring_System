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
        self.app.routes = SimpleNamespace(history=self.history, home=self.root, latest=lambda: {'cam': self.job},
                                          display_names=lambda: ({'cam': '1号方阵01号相机'}, {}))

    def add(self, ts, pid='A', run='active', kind='displacement'):
        payload = dict(pid=pid, frame_id=ts, cum_dx_mm=4, cum_dy_mm=6, mm_per_px=2)
        with self.db:
            self.db.execute('INSERT INTO results(run,kind,ts,payload) VALUES(?,?,?,?)',
                            (run, kind, ts, json.dumps(payload)))

    def request(self, query=None, status='200 OK'):
        env = {'PATH_INFO': '/api/state' if query is None else '/api/marker_window', 'QUERY_STRING': query or ''}
        return json.loads(b''.join(self.app(env, lambda code, headers: self.assertEqual(code, status))))

    def test_overview_run_scope_gaps_incremental_and_joint_windows(self):
        from utils.overview_trends import OverviewTrends
        overview = OverviewTrends(self.history.path)
        def sample(run, ts, **data):
            kind = 'spectrum' if run=='span' else 'measurement'
            self.db.execute('INSERT INTO results(run,kind,ts,payload) VALUES(?,?,?,?)',(run,kind,ts,json.dumps(data)))
        with self.db:
            for route, task in [('A','pole'),('B','marker'),('C','pole')]:
                cfg=dict(url='a.mp4' if task=='pole' else 'rtsp://127.0.0.1/x',name=route)
                self.db.execute('INSERT INTO routes VALUES(?,1,?,0)',(route,json.dumps(cfg)))
            for rid,route,started,status in [('prior','A',1,'completed'),('now','A',2,'running'),('span','B',3,'running'),('done','C',4,'completed')]:
                self.db.execute('INSERT INTO runs(id,route,version,task,started,status) VALUES(?,?,1,?,?,?)',
                                (rid,route,'marker' if route=='B' else 'pole',started,status))
            sample('prior',1,pid='P1',delta_lr_deg=999)
            sample('now',0,pid='P1',delta_lr_deg=1)
            sample('now',1,pid='P1',delta_lr_deg=5,status='INVALID')
            sample('now',0,pid='P2',delta_lr_deg=2)
            sample('span',25,pid='M1',axis='dy',valid=True,f1_hz=999)
            sample('span',30,axis='joint',span_id='S1',low_pid='M1',high_pid='M2',valid=True,f1_hz=2.5,
                   sag_selected_frequency_hz=10,offsets_mm=[-1,7],static_valid_sides=[True,False])
            sample('span',60,axis='joint',span_id='S1',low_pid='M1',high_pid='M2',valid=False,f1_hz=5,
                   offsets_mm=[1,3],static_valid_sides=[True,True])
        span,pole=overview.read()['runs']
        self.assertEqual(span['series']['frequency'][0]['points'],[(30,2.5),(60,None)])
        self.assertEqual(span['series']['sag'][1]['points'],[(30,None),(60,3)])
        self.assertEqual(pole['series']['lr'][0]['points'],[(0,1),(1,None)])
        self.assertEqual(pole['series']['lr'][1]['name'],'P2')
        known={r['run']:r['cursor'] for r in (span,pole)}
        self.assertNotIn('series',overview.read(known=known)['runs'][0])
        with self.db:
            sample('now',2,pid='P1',delta_lr_deg=-2)
        result=overview.read(True,known)['runs']
        self.assertEqual([r['run'] for r in result],['done','span','now'])
        self.assertEqual(result[-1]['series']['lr'][0]['points'][-1],(2,-2))
        with self.db:
            self.db.execute("INSERT INTO cleared_runs VALUES('now',0)")
        self.assertEqual([r['run'] for r in overview.read()['runs']],['span'])

    def test_overview_long_curve_keeps_start_extremes_and_end(self):
        from utils.overview_trends import Curve
        curve=Curve()
        for i in range(9000):
            curve.add(i,{245:77,246:-67,333:None}.get(i,1))
        self.assertLessEqual(len(curve.points),1500)
        for pt in [(0,1),(245,77),(246,-67),(333,None),(8999,1)]:
            self.assertIn(pt,curve.points)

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
        state = self.request()
        self.assertEqual(state['marker']['series'], {})
        self.assertEqual(state['marker']['cams']['cam']['name'], '1号方阵01号相机')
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

    @patch('dashboard.media_gateway.registry', return_value={'cameras': []})
    def test_legacy_files_never_shadow_managed_views(self, _registry):
        self.app.pole_cam='legacy'
        self.app.cam_info['legacy']={'branch':'pole'}
        init=self.root/'pole/legacy/init'
        init.mkdir(parents=True)
        (init/'init_frame.jpg').write_bytes(b'old')
        run_init=self.root/'active/output/marker/cam/init'
        run_init.mkdir(parents=True)
        (run_init/'init_frame.jpg').write_bytes(b'new')
        (run_init/'ecc_fixed_M1.png').write_bytes(b'template')
        (run_init/'init_state.json').write_text(json.dumps({'targets':[{'pid':'M1'}]}))
        (run_init.parent/'analysis.jpg').write_bytes(b'analysis')
        state=self.request()
        self.assertIsNone(state['pole'])
        row=state['marker']
        self.assertTrue(row['init_frame_url'].startswith('/api/route-image/active/init_frame.jpg?'))
        self.assertTrue(row['analysis_url'].startswith('/api/route-image/active/analysis.jpg?'))
        self.assertEqual(row['saved_init']['targets'][0]['template_url'],'/api/route-image/active/ecc_fixed_M1.png')
        self.app.routes.latest=lambda: {}
        self.assertIsNone(self.request()['marker'])
        self.request('cam=cam','409 Conflict')

    def test_live_pole_limit_is_not_the_alarm_event_flag(self):
        limits=dict(left_right_deg=2,total_deg=2.5,front_back_deg=0)
        rows=[dict(pid='P1',ts=i,frame_id=i,status='OK',alarm=False,delta_lr_deg=v,delta_total_deg=v)
              for i,v in enumerate([1.99999,2.1365,2.5151,13.9481])]
        state=dashboard._pole_camera_state(self.root,'cam',{},snapshot={'poles':{'P1':rows[-1]}},
                                          measurements=rows,limits=limits)
        self.assertTrue(state['alarm_any'])
        self.assertEqual([len(f['poles']['P1']['exceeded']) for f in state['timeline']],[0,1,2,2])
        self.assertFalse(dashboard._pole_exceeded(dict(rows[-1],status='INVALID'),limits))

    def test_latest_annotated_frame_only(self):
        import cv2
        import numpy as np
        from utils.analysis_preview import AnalysisPreview
        for task in ('pole','marker'):
            out=AnalysisPreview(self.root,task)
            frame=np.zeros((60,90,3),np.uint8)
            for i in range(2):
                out.update('cam',frame,[dict(pid='M1',frame_id=i,box=[5,5,55,55],quality=.8)],i)
            out.finish()
            root=self.root/task/'cam'
            self.assertEqual([f.name for f in root.iterdir()],['analysis.jpg'])
            self.assertTrue(cv2.imread(str(root/'analysis.jpg')).any())
            self.assertFalse(frame.any())
