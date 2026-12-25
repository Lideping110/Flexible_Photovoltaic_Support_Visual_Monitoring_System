import unittest
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import numpy as np
from utils.anchor import AnchorRegistry
from utils.target_guard import TargetGuard, inspect_frame, safe_mapping, layout
from marker_subpixel_tracker.identity import MarkerTrackRegistry
from marker_subpixel_tracker.gate_core import evaluate_pair
from utils.cable_force import load_force_config


SPANS = [dict(low='M1', high='M2'), dict(low='M3', high='M4')]


def detections(n):
    return [dict(id=i+1, box=[100*i, 50-20*(i%2), 100*i+12, 62-20*(i%2)]) for i in range(n)]


class GuardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.runtime = dict(output_dir=temp.name)
        self.frame = np.zeros((80, 400, 3), np.uint8)
        self.index = 0

    def camera(self, task='marker', count=4):
        s = NS(cam=dict(task=task, expected_count=count), cam_id=task, tag='guard',
               init_done=False, result_q=Queue(), anchors=AnchorRegistry(task, task),
               registry=MarkerTrackRegistry(task))
        def init(ds, ts):
            if ds:
                (s.registry if task=='marker' else s.anchors).ensure_init(ds, ts)
                s.init_done = True
        s.handle_init = init
        return s

    def step(self, s, ds, raw=-1, verify=None):
        self.index += 1
        msg = dict(ts=self.index/20, frame_id=self.index)
        result = None if raw is None else NS(boxes=range(len(ds) if raw==-1 else raw))
        args = s, self.runtime, msg, self.frame, result, ds
        if inspect_frame(*args, SPANS, verify):
            return safe_mapping(*args, verify)
        return {}

    def ready(self, s):
        for _ in range(2):
            self.assertFalse(self.step(s, detections(4)))
        self.assertEqual(len(self.step(s, detections(4))), 4)

    def test_empty_start_and_unknown(self):
        for task in ('pole','marker'):
            s = self.camera(task)
            for _ in range(3):
                self.step(s, [])
            self.assertFalse(s.init_done)
            self.assertEqual(s.result_q.qsize(), 1)
            e = s.result_q.get_nowait()
            self.assertEqual(e['event'], task+'_count_alarm')
            self.assertEqual(e['detected'], 0)
            self.assertTrue((Path(self.runtime['output_dir'])/e['snapshot'][7:]).is_file())
            self.step(s, [], None)
            self.assertIsNone(s.result_q.get_nowait()['detected'])

    def test_standalone_alarm_list(self):
        import json
        from dashboard import build_records
        s = self.camera()
        self.step(s, [])
        root = Path(self.runtime['output_dir'])
        (root/'events.jsonl').write_text(json.dumps(s.result_q.get_nowait())+'\n', encoding='utf8')
        row, = build_records(root,'pole','marker')['records']
        self.assertEqual(row['type'],'marker_count')
        self.assertTrue(row['original'].startswith('output/alarms/targets/'))

    def test_partial_extra_and_streak_reset(self):
        s = self.camera('pole', 10)
        for n in (9,11,10,10,9,10,10):
            self.assertFalse(self.step(s, detections(n)))
        self.assertFalse(s.init_done)
        self.assertEqual(len(self.step(s, detections(10))), 10)
        self.assertEqual([s.result_q.get_nowait()['detected'] for _ in range(3)], [9,11,9])
        self.assertEqual(self.step(s, detections(10)[1:])[2], 'P2')

    def test_inventory_and_restored_conflict(self):
        s = self.camera(count=None)
        for _ in range(4):
            self.assertFalse(self.step(s, detections(4)))
        self.assertFalse(s.init_done)
        for count in (None, 2):
            s = self.camera(count=count)
            s.handle_init(detections(4), 0)
            if count is None:
                self.ready(s)
            else:
                self.assertFalse(self.step(s, detections(4)))
                self.assertIn('历史基准', s.result_q.get_nowait()['detail'])
                self.assertEqual(len(s.registry.targets), 4)

    def test_raw_extra_and_recovery(self):
        s = self.camera()
        self.ready(s)
        self.step(s, detections(4), 5)
        self.assertEqual(s.result_q.get_nowait()['detected'], 5)
        ds = detections(4)
        ds[1]['id'] = 19
        for _ in range(3):
            self.assertEqual(self.step(s, ds[:1]+ds[2:]), {1:'M1',3:'M3',4:'M4'})
        for _ in range(2):
            self.assertNotIn(19, self.step(s, ds))
        self.assertEqual(self.step(s, ds)[19], 'M2')
        self.step(s, ds[1:])
        self.assertEqual(s.result_q.qsize(), 2)

    def test_equal_count_foreign_and_swapped_ids(self):
        for swap in (True,False):
            s = self.camera()
            self.ready(s)
            ds = detections(4)
            if swap:
                ds[0]['id'], ds[1]['id'] = 2, 1
            else:
                ds[1] = dict(id=9, box=[600,40,612,52])
            m = self.step(s, ds)
            self.assertNotIn('M2', m.values())
            self.assertEqual(m[3], 'M3')
            self.assertIn('M2', s.result_q.get_nowait()['detail'])

    def test_same_position_new_id_and_independent_cameras(self):
        s, other = self.camera(), self.camera()
        self.ready(s)
        self.ready(other)
        ds = detections(4)
        ds[1]['id'] = 8
        for _ in range(2):
            self.assertNotIn(8,self.step(s,ds))
            self.assertEqual(len(self.step(other,detections(4))),4)
        self.assertEqual(s.result_q.qsize(),1)
        self.assertTrue(other.result_q.empty())
        self.assertEqual(self.step(s,ds)[8],'M2')

    def test_relock_requires_appearance(self):
        s = self.camera()
        self.ready(s)
        self.step(s, detections(3))
        for _ in range(5):
            self.assertNotIn(4, self.step(s, detections(4), verify=lambda p,d: p!='M4'))

    def test_topology_and_feature_validation(self):
        self.assertEqual(layout('marker',2,SPANS), [('M1','M2')])
        with self.assertRaises(ValueError):
            layout('marker',3,SPANS)
        s = self.camera()
        ds = detections(4)
        ds[1]['box'] = [100,60,112,72]
        for _ in range(3):
            self.assertFalse(self.step(s,ds))
        self.assertIn('高低侧',s.result_q.get_nowait()['detail'])
        self.step(s,detections(4),verify=lambda p,d:False)
        self.assertIn('定位',s.result_q.get_nowait()['detail'])
        self.ready(s)

    def test_single_side_isolation(self):
        rows = [dict(frame_id=i,source_fps=20,raw_track_id=1,measurement_valid=True,
                     continuous=True,dy_mm=2.,t=i/20) for i in range(600)]
        other = [dict(r,raw_track_id=2) for r in rows]
        other[10]['identity_blocked'] = True
        pair = evaluate_pair(rows,other,load_force_config()['paired_model'],30)
        self.assertEqual(pair['static_valid_sides'], [True,False])
        self.assertFalse(pair['valid'])
        self.assertEqual(pair['reason'],'identity_unconfirmed')
