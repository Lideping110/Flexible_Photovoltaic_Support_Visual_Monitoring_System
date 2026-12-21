import json
import os
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

import cv2
import numpy as np

from marker_subpixel_tracker.spectrum import run_spectrum_analyzer
from route_service import ROOT, RouteService, finish_run, read_config
from utils import live_baseline as lb
from utils.capture import _camera_loop
from utils.common import SENTINEL
from utils.managed_db import connection


def image():
    rng = np.random.default_rng(42)
    return cv2.GaussianBlur(rng.integers(0, 256, (200, 240, 3), dtype=np.uint8), (3,3), 0)


def state(cid, y):
    return dict(cam_id=cid, branch='marker', targets=[dict(pid='M2', box=[145, 135, 170, 170],
                                                           baseline=dict(center=[155,y], mm_per_px=.5))])


class FixedBackgroundTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.frame = image()
        self.guard = dict(restore=False, roi=[5,5,110,110], size=[240,200])

    def verify(self, frames):
        cap = Mock()
        cap.read.side_effect = [(True, f) for f in frames]
        cap.grab.return_value = True
        return lb.verify_connection(cap, threading.Event(), 2, self.guard, self.folder, self.folder)

    def test_structure_movement_outside_roi_does_not_change_reference(self):
        self.assertTrue(self.verify([self.frame]*3))
        raw = (self.folder/lb.REFERENCE).read_bytes()
        self.guard['restore'] = True
        moved = self.frame.copy()
        moved[125:,:,:] = 100
        self.assertTrue(self.verify([moved]*3))
        self.assertEqual((self.folder/lb.REFERENCE).read_bytes(), raw)
        self.assertEqual(lb.read_report(self.folder)['phase'], 'targets')

    def test_affine_change_partial_frames_and_blank_rejected(self):
        self.assertTrue(self.verify([self.frame]*3))
        self.guard['restore'] = True
        shift = cv2.warpAffine(self.frame, np.float32([[1,0,3],[0,1,0]]), (240,200))
        with self.assertRaisesRegex(ValueError, '不一致|无法可靠对齐'):
            self.verify([self.frame,self.frame,shift])
        with self.assertRaisesRegex(ValueError, '纹理不足'):
            self.verify([np.zeros_like(self.frame)]*3)
        with self.assertRaisesRegex(ValueError, '分辨率'):
            self.verify([self.frame[:155]]*3)

    def test_capture_disconnect_ends_session_without_reopening(self):
        init=self.folder/'output'/'marker'/'cam'/'init'
        init.mkdir(parents=True)
        cap=Mock()
        cap.read.return_value=True,self.frame
        cap.get.return_value=2
        cap.grab.side_effect=[True,False]
        cap.retrieve.return_value=True,self.frame
        out, events=queue.Queue(4),queue.Queue()
        with patch('utils.capture.open_camera',return_value=cap) as opened:
            _camera_loop({'id':'cam','url':'rtsp://mock/stream'}, out, events, threading.Event(),
                         'marker',None,False,0,guard=self.guard,output_dir=self.folder/'output')
        opened.assert_called_once()
        self.assertEqual(lb.read_report(self.folder)['phase'],'disconnected')
        self.assertEqual(out.get_nowait()['frame_id'],0)
        self.assertEqual(out.get_nowait(),SENTINEL)

    def run_restored_capture(self, connectors, stop_after=None):
        output = self.folder/'output'
        init = output/'marker'/'cam'/'init'
        init.mkdir(parents=True)
        lb.save_image(init/lb.REFERENCE, self.frame)
        self.guard['restore'] = True
        stop = threading.Event()
        out, events = queue.Queue(), queue.Queue()
        def release_frame():
            if stop_after is not None and out.qsize() >= stop_after - 1:
                stop.set()
            return True, self.frame
        for cap in connectors:
            if cap is not None:
                cap.retrieve.side_effect = release_frame
        with patch('utils.capture.open_camera', side_effect=connectors) as opened:
            _camera_loop({'id':'cam','url':'rtsp://mock/stream'}, out, events, stop,
                         'marker',None,False,0,guard=self.guard,output_dir=output)
        items = list(out.queue)
        self.assertEqual(items.pop(), SENTINEL)
        return items, opened.call_count

    def connector(self, review_frame):
        cap = Mock()
        cap.read.return_value = True, review_frame
        cap.get.return_value = 2
        cap.grab.side_effect = [True, False]
        return cap

    def test_reconnect_passes_background_and_starts_monotonic_epoch(self):
        items, count = self.run_restored_capture([self.connector(self.frame) for _ in range(2)], 2)
        self.assertEqual(count, 2)
        self.assertEqual([m['capture_epoch'] for m in items], [0, 1])
        self.assertLess(items[0]['ts'], items[1]['ts'])
        self.assertLess(items[0]['frame_id'], items[1]['frame_id'])

    def test_reconnect_rejects_shift_before_sending_frames(self):
        shift = cv2.warpAffine(self.frame, np.float32([[1,0,3],[0,1,0]]), (240,200))
        items, count = self.run_restored_capture([self.connector(self.frame), self.connector(shift)])
        self.assertEqual(count, 2)
        self.assertEqual([m['capture_epoch'] for m in items], [0])
        self.assertEqual(lb.read_report(self.folder)['phase'], 'blocked')

    def test_flapping_reconnect_exhausts_retry_budget(self):
        items, count = self.run_restored_capture([self.connector(self.frame) for _ in range(4)])
        self.assertEqual(count, 4)
        self.assertEqual([m['capture_epoch'] for m in items], [0, 1, 2, 3])
        self.assertEqual(lb.read_report(self.folder)['phase'], 'disconnected')

    def test_worker_guard_rebinds_history_without_changing_zero(self):
        target = state('cam', 150)['targets'][0]
        targets = {'M2': target}
        init = self.folder/'output'/'marker'/'cam'/'init'
        session = SimpleNamespace(init_dir=init, cam={'task':'marker'})
        guard = dict(self.guard, restore=True)
        near = {'id':9,'box':[145,141,170,176]}
        for expected in (False, False, True):
            self.assertEqual(lb.allow_measurements(session, guard, targets, [near], 'raw_id',
                                                  loaded=True), expected)
        self.assertEqual(target['raw_id'], 9)
        self.assertEqual(target['baseline']['center'], [155,150])

    def test_spectrum_discards_pre_break_and_terminal_windows(self):
        incoming, result = queue.Queue(), queue.Queue()
        def sample(ts):
            incoming.put(dict(cam_id='cam',pid='M2',t=ts,dx_mm=0,dy_mm=0,source_fps=4))
        for t in (0, .25, .5, .75):
            sample(t)
        incoming.put(dict(kind='capture_break',cam_id='cam',t=1.25))
        for t in (1.25, 1.50, 1.75, 2, 2.25, 2.50, 2.75, 3, 3.25, 3.50, 3.75):
            sample(t)
        incoming.put(dict(kind='camera_done',cam_id='cam',discard_partial=True))
        incoming.put(SENTINEL)
        run_spectrum_analyzer(1, 0, 4, incoming, result, threading.Event())
        self.assertEqual({r['data']['t0'] for r in result.queue if r['kind']=='spectrum'}, {2})
        self.assertEqual([r['kind'] for r in result.queue][-1], 'spectrum_done')

    def test_target_requires_three_stable_unique_observations(self):
        target=state('a',150)['targets'][0]
        review=lb.TargetReview('marker', self.folder, {'M2':target}, self.guard['roi'])
        near={'id':9,'box':[145,141,170,176]}
        self.assertIsNone(review.observe([near,dict(near,id=10)]))
        self.assertIsNone(review.observe([near], lambda *_: False))
        self.assertIsNone(review.observe([near]))
        self.assertIsNone(review.observe([near]))
        self.assertEqual(review.observe([near]),{'M2':9})
        self.assertEqual((156-target['baseline']['center'][1])*.5,3)
        self.assertEqual(lb.read_report(self.folder)['phase'],'ready')

    def test_roi_overlap_and_incomplete_zero_are_blocked(self):
        with self.assertRaisesRegex(ValueError,'覆盖'):
            lb.check_roi_targets([140,140,100,100], state('a',150)['targets'])
        broken=state('a',None)
        with self.assertRaisesRegex(ValueError,'原零点不完整'):
            lb.saved_targets(json.dumps(broken),'a','marker')
        for mode,n in [('world_3d',6),('image_relative',5)]:
            pole=state('a',150)
            pole['branch']='pole'
            pole['targets'][0]['baseline']=dict(mode=mode,values=[0.]*n)
            self.assertEqual(len(lb.saved_targets(json.dumps(pole),'a','pole',mode)),1)


class ManagedLiveRouteTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('PV_POSTGRES_DSN',None)
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.service=RouteService(ROOT/'config.yaml', state=temp.name)
        self.service.probe=Mock(return_value=dict(width=240,height=200,fps=2))
        self.service.launch=Mock()

    def publish(self, cid, version=0, **overrides):
        route=self.service.template(dict(id=cid,task='marker'))
        route.update(dict(url=f'rtsp://mock/{cid}',device_id=cid,live_roi=[5,5,110,110]), **overrides)
        return self.service.publish(route,version)['version']

    def finish_first(self, rid, cid, y, legacy=False):
        folder=self.service.home/rid
        init=folder/'output'/'marker'/cid/'init'
        init.mkdir(parents=True)
        lb.save_image(init/'init_frame.jpg',image())
        (init/'init_state.json').write_text(json.dumps(state(cid,y)),encoding='utf8')
        if not legacy:
            lb.save_image(init/lb.REFERENCE,image())
            lb.save_image(init/lb.CURRENT,image())
            lb.report(folder,'ready','verified')
        with connection(self.service.db) as db:
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'displacement',1,'{}')",(rid,))
            finish_run(db,folder,'stopped',2)
            return db.execute('SELECT baseline FROM runs WHERE id=?',(rid,)).fetchone()[0]

    def test_a_b_a_uses_archived_original_and_not_recovery_frame(self):
        for cid,y in [('a',150),('b',155)]:
            version=self.publish(cid)
            self.assertEqual(self.service.start(cid,version,'ask'+cid),{'requires_baseline':True})
            rid=self.service.start(cid,version,'first'+cid,True)['id']
            self.finish_first(rid,cid,y)
        rid=self.service.start('a',1,'seconda')['id']
        folder=self.service.home/rid
        init=folder/'output'/'marker'/'a'/'init'
        self.assertFalse((init/lb.CURRENT).exists())
        self.assertEqual(json.loads((init/'init_state.json').read_bytes())['targets'][0]['baseline']['center'],[155,150])
        self.assertTrue(read_config(folder/'config.yaml')['runtime']['capture']['live_baseline']['restore'])
        lb.report(folder,'blocked','blocked example')
        with connection(self.service.db) as db:
            finish_run(db,folder,'failed',3)
        result=next(r for r in self.service.status()['runs'] if r['id']==rid)
        self.assertEqual(result['note'],'blocked example')
        self.assertTrue(result['review_images']['reference'].endswith('/live_reference.jpg'))

    def test_deleted_assets_cannot_be_treated_as_first_baseline(self):
        self.publish('a')
        rid = self.service.start('a',1,'first',True)['id']
        baseline = self.finish_first(rid,'a',150)
        with connection(self.service.db) as db:
            db.execute('DELETE FROM assets WHERE baseline=?', (baseline,))
        with self.assertRaisesRegex(ValueError,'禁止自动重置零点'):
            self.service.start('a',1,'retry',True)

    def test_legacy_corruption_incompatible_config_and_explicit_new_view(self):
        self.publish('a')
        rid=self.service.start('a',1,'firsta',True)['id']
        baseline=self.finish_first(rid,'a',150,legacy=True)
        with self.assertRaisesRegex(ValueError,'缺少无标注原图'):
            self.service.start('a',1,'legacy',True)
        with connection(self.service.db) as db:
            db.execute('INSERT INTO assets VALUES(?,?,?,?)',(baseline,lb.REFERENCE,b'corrupt','wrong'))
        with self.assertRaisesRegex(ValueError,'文件损坏'):
            self.service.start('a',1,'corrupt',True)
        self.publish('a',1,device_id='other-device')
        with self.assertRaisesRegex(ValueError,'不兼容'):
            self.service.start('a',2,'different',True)
        self.publish('a',2,view='new-view')
        self.assertEqual(self.service.start('a',3,'new'),{'requires_baseline':True})


if __name__=='__main__':
    unittest.main()
