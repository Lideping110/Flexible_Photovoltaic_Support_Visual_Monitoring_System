"""Recovery regression tests for the managed SQLite alarm outbox."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from route_service import SCHEMA
from utils.result_store import ResultStore, candidate


class AlarmRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        state = Path(tmp.name)
        self.rid = 'c' * 32
        self.output = state / self.rid / 'output'
        self.output.mkdir(parents=True)
        config = {'pole': {'alarm': {'left_right_deg': 2, 'front_back_deg': 0, 'total_deg': 0}},
                  'marker': {'alarm': {'amplitude_mm': 20, 'deflection_mm': 10}}}
        (self.output.parent / 'config.yaml').write_text(yaml.safe_dump(config), 'utf8')
        self.dbfile = state / 'monitoring.sqlite3'
        with sqlite3.connect(self.dbfile) as db:
            db.executescript(SCHEMA)
            db.execute('INSERT INTO runs(id) VALUES(?)', (self.rid,))
        db.close()

    def store(self):
        store = ResultStore(self.output, self.rid)
        self.addCleanup(store.db.close)
        return store

    def alarms(self):
        with sqlite3.connect(self.dbfile) as db:
            alarms = [json.loads(row[0]) for row in db.execute("SELECT payload FROM results WHERE kind='alarm' ORDER BY id")]
        db.close()
        return alarms

    def pole(self, seq, value, status='OK'):
        return dict(kind='measurement', cam_id='pole', ts=float(seq),
                    data=dict(pid='P1', frame_id=seq, delta_lr_deg=value, status=status))

    def test_target_alarm_replay_and_duplicate(self):
        store = self.store()
        msg = dict(kind='event', event='marker_count_alarm', cam_id='cam', id='a'*32,
                   frame_id=0, ts=0., detected=0, initial=None, expected=4, detail='未检测到目标')
        candidate(self.output, 'p0_COUNT_'+msg['id']+'.jpg', np.zeros((100, 400, 3), np.uint8))
        with patch.object(store, 'replay', side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):
                store.add(msg)
        store.db.close()
        resumed = self.store()
        self.assertEqual(resumed.replay(), 1)
        resumed.add(msg)
        alarm, = self.alarms()
        self.assertEqual(alarm['hits'][0]['metric'], 'target_count')
        self.assertEqual(alarm['hits'][0]['value'], 0)
        self.assertIsNotNone(cv2.imread(str(self.output/'evidence'/alarm['image'])))
        resumed.add(dict(msg, id='b'*32, event='pole_count_alarm', detected=None, expected=None))
        self.assertEqual(self.alarms()[1]['evidence_state'], 'missing')
        self.assertEqual(resumed.db.execute("SELECT count(*) FROM results WHERE kind='measurement'").fetchone()[0], 0)

    def test_crash_at_both_commit_boundaries(self):
        store = self.store()
        message = self.pole(1, 4.0)
        image = np.zeros((100, 320, 3), np.uint8)
        candidate(self.output, 'p1_P1.jpg', image)
        path = self.output / 'candidates/p1_P1.jpg'
        with patch.object(store, 'replay', side_effect=RuntimeError('interrupted after result commit')):
            with self.assertRaises(RuntimeError):
                store.add(message)
        self.assertEqual(store.db.execute('SELECT count(*) FROM results').fetchone()[0], 1)
        self.assertEqual(store.db.execute('SELECT processed_at FROM managed_alarm_jobs').fetchone(), (None,))
        store.db.close()
        recovery = self.store()
        real_evidence = recovery._evidence

        def interrupt(*args):
            real_evidence(*args)
            raise RuntimeError('interrupted after evidence rename')

        with patch.object(recovery, '_evidence', side_effect=interrupt):
            with self.assertRaises(RuntimeError):
                recovery.replay()
        self.assertEqual(self.alarms(), [])
        self.assertEqual(recovery.db.execute('SELECT count(*) FROM managed_alarm_active').fetchone()[0], 0)
        self.assertTrue(path.exists())
        recovery.db.close()
        resumed = self.store()
        self.assertEqual(resumed.replay(), 1)
        self.assertEqual(resumed.replay(), 0)
        resumed.add(message)
        alarm, = self.alarms()
        self.assertEqual(alarm['evidence_state'], 'ready')
        self.assertIsNotNone(cv2.imread(str(self.output / 'evidence' / alarm['image'])))
        self.assertEqual(len(list((self.output / 'evidence').glob('*.jpg'))), 1)
        self.assertFalse(path.exists())
        self.assertEqual(resumed.db.execute("SELECT count(*) FROM results WHERE kind='measurement'").fetchone()[0], 1)

    def test_episode_state_survives_process_and_missing_is_explicit(self):
        store = self.store()
        store.add(self.pole(1, 3.2))
        store.db.close()
        resumed = self.store()
        resumed.add(self.pole(2, 0, 'MISSING'))
        resumed.add(self.pole(3, 4.0))
        self.assertEqual(len(self.alarms()), 1)
        resumed.add(self.pole(4, 0.2))
        resumed.add(self.pole(5, -3.3))
        self.assertEqual([a['evidence_reason'] for a in self.alarms()], ['candidate_missing'] * 2)
        with self.assertRaisesRegex(ValueError, '不同观测'):
            resumed.add(self.pole(5, 5.0))
        self.assertEqual(len(self.alarms()), 2)

    def test_invalid_window_and_independent_thresholds(self):
        store = self.store()
        for seq, valid, amp, defl in [(0, False, 35, 20), (1, True, 35, 5), (2, True, 35, 20)]:
            store.add(dict(kind='window', cam_id='marker', ts=(seq+1)*30,
                           data=dict(pid='M1', window=seq, valid=valid, t0=seq*30, t1=(seq+1)*30,
                                     amplitude_mm=amp, deflection_mm=defl)))
        self.assertEqual([[h['metric'] for h in a['hits']] for a in self.alarms()],
                         [['amplitude_mm'], ['deflection_mm']])


if __name__ == '__main__':
    unittest.main()
