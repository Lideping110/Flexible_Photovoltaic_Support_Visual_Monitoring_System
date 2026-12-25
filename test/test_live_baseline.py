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

from marker_subpixel_tracker.continuous_localization import ContinuousLocalizer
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


class LiveRestoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.frame = image()
        self.guard = dict(restore=False, size=[240,200])

    def test_missing_or_partial_state_never_falls_back_to_fresh_detection(self):
        from marker_subpixel_tracker.worker import MarkerCameraSession
        from pole_tilt_monitor.worker import PoleCameraSession
        for task, cls in [('marker', MarkerCameraSession), ('pole', PoleCameraSession)]:
            init = self.folder/'output'/task/'cam'/'init'
            init.mkdir(parents=True)
            session = SimpleNamespace(cam_id='cam', cam={'task':task}, init_dir=init, init_done=False,
                                      persist_flag=True, restore_only=True, state_path=init/'init_state.json')
            for value in (None, '{', json.dumps(dict(state('cam',None),branch=task))):
                if value:
                    session.state_path.write_text(value)
                with self.assertRaisesRegex(ValueError, '禁止自动初始化'):
                    cls.handle_init(session, [{'id':1,'box':[0,0,5,5]}], 0)
                self.assertFalse(session.init_done)
        self.assertEqual(lb.read_report(self.folder)['phase'], 'blocked')

    def run_restored_capture(self, connectors, stop_after=None, restore=True):
        output = self.folder/'output'
        init = output/'marker'/'cam'/'init'
        init.mkdir(parents=True)
        self.guard['restore'] = restore
        stop = threading.Event()
        class FrameQueue(queue.Queue):
            def put_nowait(self, item):
                super().put_nowait(item)
                if stop_after is not None and self.qsize() >= stop_after:
                    stop.set()

        out, events = FrameQueue(), queue.Queue()
        for cap in connectors:
            if cap is not None:
                cap.retrieve.side_effect = [(True, frame) for frame in cap.frames]
        with patch('utils.capture.open_camera', side_effect=connectors) as opened:
            _camera_loop({'id':'cam','url':'rtsp://mock/stream'}, out, events, stop,
                         'marker',None,False,0,guard=self.guard,output_dir=output)
        items = list(out.queue)
        self.assertEqual(items.pop(), SENTINEL)
        return items, opened.call_count

    def connector(self, review_frame, startup=()):
        cap = Mock()
        cap.frames = [*startup, *[review_frame]*3]
        cap.read.side_effect = AssertionError("No separate background check")
        cap.get.return_value = 2
        cap.grab.side_effect = [True]*len(cap.frames) + [False]
        return cap

    def test_reconnect_starts_monotonic_epoch_without_reference_image(self):
        items, count = self.run_restored_capture([self.connector(self.frame) for _ in range(2)], 2)
        self.assertEqual(count, 2)
        self.assertEqual([m['capture_epoch'] for m in items], [0, 1])
        self.assertLess(items[0]['ts'], items[1]['ts'])
        self.assertLess(items[0]['frame_id'], items[1]['frame_id'])

    def test_changed_background_never_triggers_initialization_or_blocks_capture(self):
        changed = 255 - self.frame
        items, count = self.run_restored_capture([self.connector(self.frame), self.connector(changed)], 2)
        self.assertEqual(count, 2)
        self.assertEqual([m['capture_epoch'] for m in items], [0,1])
        self.assertEqual(lb.read_report(self.folder)['phase'], 'targets')

    def test_gray_startup_and_reconnect_frames_never_reach_worker(self):
        gray = np.full_like(self.frame, 128)
        gray[:, 10:30] = 130
        items, count = self.run_restored_capture([
            self.connector(self.frame, (gray, self.frame, gray)),
            self.connector(self.frame, (gray,)),
        ], 2)
        self.assertEqual(count, 2)
        self.assertEqual([m['capture_epoch'] for m in items], [0,1])
        self.assertEqual(items[0]['frame_id'], 5)
        for msg in items:
            np.testing.assert_array_equal(msg['frame'], self.frame)

    def test_gray_only_does_not_mark_connected_or_enqueue_analysis(self):
        gray = np.full_like(self.frame, 128)
        items, count = self.run_restored_capture([self.connector(gray) for _ in range(4)])
        self.assertEqual((items, count), ([], 4))
        self.assertEqual(lb.read_report(self.folder)['phase'], 'disconnected')

    def test_manual_run_reconnects_but_must_restore_after_break(self):
        items, count = self.run_restored_capture([self.connector(self.frame) for _ in range(2)], 2, restore=False)
        self.assertEqual([m['capture_epoch'] for m in items], [0,1])
        self.assertEqual(count, 2)
        session = SimpleNamespace(init_dir=self.folder/'output'/'marker'/'cam'/'init', restore_only=True)
        self.assertFalse(lb.allow_measurements(session,self.guard,{},[],'raw_id',loaded=False))
        self.assertEqual(lb.read_report(self.folder)['phase'], 'blocked')

    def test_changed_resolution_still_blocks_capture(self):
        items, _ = self.run_restored_capture([self.connector(self.frame[:155])])
        self.assertEqual(items, [])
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

    def test_pole_file_timing_excludes_warmup_without_saving_preview(self):
        from pole_tilt_monitor import worker
        cfg = read_config(ROOT / 'config.yaml')
        cfg['_config_dir'] = str(ROOT)
        cfg['runtime'].update(managed_run='test', output_dir=str(self.folder))
        cfg['runtime']['capture'].pop('live_baseline', None)
        frames, result = queue.Queue(), queue.Queue()
        for i in range(2):
            frames.put(dict(frame_id=i, ts=i/25, frame=self.frame))
        frames.put(SENTINEL)
        clock = self.enterContext(patch('utils.common.time.monotonic', return_value=0))
        self.enterContext(patch.object(worker, 'select_model_weights', return_value='test'))
        self.enterContext(patch.object(worker, 'PoleCameraSession'))
        self.enterContext(patch.object(worker, 'tracker_update', return_value=[]))
        engine = self.enterContext(patch.object(worker, 'SegInference')).from_config.return_value
        engine.warmup.side_effect = lambda: setattr(clock, 'return_value', 20)
        def predict(frames):
            clock.return_value += 1.25
            return [None]
        engine.predict.side_effect = predict
        worker.run_pole_inference(cfg, [dict(id='cam', url='test.mp4')], {'cam':frames}, result, threading.Event())
        self.assertEqual(result.queue[-1]['kind'], 'camera_done')
        self.assertEqual(result.queue[-1]['analysis_elapsed_s'], 2.5)
        self.assertFalse(list(self.folder.rglob('analysis.jpg')))

    def test_single_span_and_double_span_cameras_share_mapping(self):
        incoming, result = queue.Queue(), queue.Queue()
        for frame in range(4):
            for cam, count in [('double', 4), ('single', 2), ('one_side', 1)]:
                for i in range(1, count+1):
                    incoming.put(dict(cam_id=cam, pid=f'M{i}', t=frame/4, dx_mm=0, dy_mm=0,
                                      frame_id=frame, source_fps=4, raw_track_id=i))
        incoming.put(dict(kind='camera_done', cam_id='single', analysis_started=33.25))
        incoming.put(SENTINEL)
        with patch('marker_subpixel_tracker.spectrum.time.monotonic', return_value=44):
            run_spectrum_analyzer(1, 0, 4, incoming, result, threading.Event())
        single = [r for r in result.queue if r['cam_id']=='single']
        self.assertEqual(single[-1]['kind'], 'spectrum_done')
        self.assertEqual(single[-1]['analysis_elapsed_s'], 10.75)
        pairs = {(row['cam_id'], row['data']['span_id']): row['data'] for row in result.queue
                 if row['kind']=='spectrum' and row['data'].get('axis')=='joint'}
        self.assertEqual(set(pairs), {('single','S1'), ('double','S1'), ('double','S2'), ('one_side','S1')})
        self.assertEqual(pairs['single','S1']['high_pid'], 'M2')
        self.assertFalse(pairs['one_side','S1']['valid'])
        self.assertIsNone(pairs['one_side','S1']['f1_hz'])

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
        self.assertIsNone(result.queue[-1]['analysis_elapsed_s'])

    def test_target_requires_three_stable_unique_observations(self):
        target=state('a',150)['targets'][0]
        review=lb.TargetReview('marker', self.folder, {'M2':target})
        near={'id':9,'box':[145,141,170,176]}
        self.assertIsNone(review.observe([near,dict(near,id=10)]))
        self.assertIsNone(review.observe([near], lambda *_: False))
        self.assertIsNone(review.observe([near]))
        self.assertIsNone(review.observe([near]))
        self.assertEqual(review.observe([near]),{'M2':9})
        self.assertEqual((156-target['baseline']['center'][1])*.5,3)
        self.assertEqual(lb.read_report(self.folder)['phase'],'ready')

    def test_incomplete_zero_is_blocked(self):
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
        route.update(dict(url=f'rtsp://mock/{cid}',device_id=cid), **overrides)
        return self.service.publish(route,version)['version']

    def finish_first(self, rid, cid, y, legacy=False, missing_template=False):
        folder=self.service.home/rid
        init=folder/'output'/'marker'/cid/'init'
        init.mkdir(parents=True)
        loc = ContinuousLocalizer({})
        loc.attach_init(init, cid)
        loc.resolve('M2', image()[:,:,0], [145,135,170,170], [155,y], True, 1, 2)
        if missing_template:
            (init/'ecc_fixed_M2.npy').unlink()
        (init/'init_frame.jpg').write_bytes(b'frame')
        (init/'init_state.json').write_text(json.dumps(state(cid,y)),encoding='utf8')
        if not legacy:
            (init/lb.REFERENCE).write_bytes(b'old reference')
            (init/lb.CURRENT).write_bytes(b'current')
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
        self.assertEqual(self.service.start('a',1,'retry'), {'requires_baseline':True})
        self.service.launch.assert_called_once()

    def test_legacy_baseline_without_raw_background_and_incompatible_config(self):
        self.publish('a')
        rid=self.service.start('a',1,'firsta',True)['id']
        key=self.finish_first(rid,'a',150,legacy=True)
        with connection(self.service.db) as db:
            signature=db.execute('SELECT signature FROM baseline_versions WHERE baseline=?',(key,)).fetchone()[0]
            db.execute('UPDATE assets SET baseline=? WHERE baseline=?',(signature,key))
            db.execute('DELETE FROM baseline_versions')
            old = json.loads(db.execute("SELECT config FROM routes WHERE id='a'").fetchone()[0])
            old['live_roi']=[999,999,500,500]
            db.execute("UPDATE routes SET config=? WHERE id='a'",(json.dumps(old),))
        run = self.service.start('a',1,'legacy')['id']
        with connection(self.service.db) as db:
            finish_run(db,self.service.home/run,'stopped',3)
            db.execute("UPDATE assets SET checksum='wrong' WHERE baseline=?",(signature,))
        with self.assertRaisesRegex(ValueError,'文件损坏'):
            self.service.start('a',1,'corrupt')
        self.publish('a',1,device_id='other-device')
        self.assertEqual(self.service.start('a',2,'different'),{'requires_baseline':True})

    def test_numeric_format_change_reuses_old_signature_but_not_a_changed_view(self):
        import hashlib
        from route_service import _baseline_fields, _baseline_signature, dump
        r = self.service
        self.publish('a')
        key = self.finish_first(r.start('a', 1, 'first', True)['id'], 'a', 150)
        with connection(r.db) as db:
            old = json.loads(db.execute("SELECT config FROM routes WHERE id='a'").fetchone()[0])
            old['static']['design_temperature_c'] = 20.0
            info = r.probe.return_value
            fields = _baseline_fields(old, 'a', info)
            legacy = hashlib.sha256(dump(fields).encode()).hexdigest()
            db.execute('UPDATE baseline_versions SET signature=? WHERE baseline=?', (legacy, key))
            db.execute("UPDATE routes SET config=? WHERE id='a'", (dump(old),))
            new = json.loads(dump(old))
            new['static']['design_temperature_c'] = 20
            self.assertEqual(_baseline_signature(fields), _baseline_signature(_baseline_fields(new, 'a', info)))
            db.execute("INSERT INTO routes VALUES('a',2,?,1)", (dump(new),))
        with patch.object(r, 'with_parameters', side_effect=lambda cfg, params: cfg):
            rid = r.start('a', 2, 'restore')['id']
            with connection(r.db) as db:
                self.assertEqual(db.execute('SELECT baseline FROM runs WHERE id=?', (rid,)).fetchone()[0], key)
                finish_run(db, r.home/rid, 'stopped', 3)
                new['view'] = 'other'
                db.execute("INSERT INTO routes VALUES('a',3,?,2)", (dump(new),))
            self.assertEqual(r.start('a', 3, 'changed'), {'requires_baseline': True})

    def test_manual_replacement_preserves_prior_version_until_success_and_across_restart(self):
        r=self.service
        self.publish('a')
        first=self.finish_first(r.start('a',1,'first',True)['id'],'a',150)
        failed=r.start('a',1,'failed',True)['id']
        self.assertFalse((r.home/failed/'output'/'marker'/'a'/'init'/'init_state.json').exists())
        with connection(r.db) as db:
            finish_run(db,r.home/failed,'failed',3)
        restore=r.start('a',1,'retry')['id']
        with connection(r.db) as db:
            self.assertEqual(db.execute('SELECT baseline FROM runs WHERE id=?',(restore,)).fetchone()[0],first)
            finish_run(db,r.home/restore,'stopped',4)
        second=self.finish_first(r.start('a',1,'replace',True)['id'],'a',160,legacy=True)
        self.assertNotEqual(first,second)
        restart=RouteService(ROOT/'config.yaml',state=r.home)
        restart.launch, restart.probe=Mock(), r.probe
        run=restart.start('a',1,'restart')['id']
        init=r.home/run/'output'/'marker'/'a'/'init'
        self.assertEqual(json.loads((init/'init_state.json').read_bytes()),state('a',160))
        self.assertEqual({s['key'] for s in restart.saved_baselines('marker')},{first,second})

    def test_missing_ecc_template_does_not_replace_working_baseline(self):
        r = self.service
        self.publish('a')
        first = self.finish_first(r.start('a',1,'first',True)['id'],'a',150)
        partial = r.start('a',1,'partial',True)['id']
        self.finish_first(partial,'a',160,missing_template=True)
        restored = r.start('a',1,'restore')['id']
        with connection(r.db) as db:
            self.assertIn('未更新底库', db.execute('SELECT note FROM runs WHERE id=?',(partial,)).fetchone()[0])
            self.assertEqual(db.execute('SELECT baseline FROM runs WHERE id=?',(restored,)).fetchone()[0],first)

    def test_missing_inventory_neither_starts_nor_stops(self):
        r = self.service
        self.publish('a')
        plan = r.save_task(dict(route='a',task='marker',version=1))
        item = dict(id=plan['id'],version=1,request='again')
        for active in (False, True):
            if active:
                item['run'] = r.start('a',1,'legacy',True)['id']
            report = r.dispatch('initialize-tasks',dict(items=[item],confirmed=True))
            self.assertIn('预期目标数量', report['failed'][0]['error'])
            self.assertFalse(report['submitted'])
            self.assertEqual(r.launch.call_count, int(active))
        self.assertFalse((r.home/item['run']/'STOP').exists())

    def test_initialization_stop_timeout_does_not_start_another_run(self):
        r = self.service
        self.publish('a', expected_count=4)
        plan = r.save_task(dict(route='a',task='marker',version=1))
        old = r.start('a',1,'first',True)['id']
        item = dict(id=plan['id'],version=1,run=old,request='again')
        with patch('route_service.time.monotonic',side_effect=[0, 76]):
            report = r.dispatch('initialize-tasks',dict(items=[item],confirmed=True))
        self.assertIn('超时', report['failed'][0]['error'])
        self.assertFalse(report['submitted'])
        r.launch.assert_called_once()

    def test_manual_batch_waits_for_exact_run_and_does_not_repeat_on_retry(self):
        r=self.service
        items=[]
        for cid in ('a','b'):
            self.publish(cid, expected_count=4)
            task=r.save_task(dict(route=cid,task='marker',version=1))
            items.append(dict(id=task['id'],version=1,request='init'+cid))
        old=r.start('a',1,'original',True)['id']
        items[0]['run']=old
        def finish_stopping(_):
            self.assertTrue((r.home/old/'STOP').exists())
            with connection(r.db) as db:
                finish_run(db,r.home/old,'stopped',4)
        data=dict(items=items,confirmed=True)
        with patch('route_service.time.sleep',side_effect=finish_stopping):
            report=r.dispatch('initialize-tasks',data)
        self.assertEqual(set(report['submitted']),{i['id'] for i in items})
        self.assertEqual(r.launch.call_count,3)
        self.assertEqual(len(r.dispatch('initialize-tasks',data)['skipped']),2)
        stale=r.dispatch('initialize-tasks',dict(items=[dict(items[0],request='stale')],confirmed=True))
        self.assertIn('已变更',stale['failed'][0]['error'])
        self.assertEqual(r.launch.call_count,3)


if __name__=='__main__':
    unittest.main()
