import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

from camera_manager import ExternalCameraManager
from route_service import ROOT, RouteService, dump, read_config
from utils.managed_db import connection


class RouteManagementTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.video = self.home / 'recording.mp4'
        self.video.write_bytes(b'fixture')
        self.config = self.home / 'config.yaml'
        cfg = read_config(ROOT / 'config.yaml')
        cfg['cameras'] = [dict(id='localvideo', url='recording.mp4', task='marker', enabled=False)]
        self.config.write_text(yaml.safe_dump(cfg), encoding='utf8')
        self.routes = RouteService(self.config, self.home)

    def pole_config(self, cid, name, focal=800):
        cfg = self.routes.template()
        cfg.update(id=cid, name=name, url='recording.mp4', expected_count=1, calibration={
            'K': [[focal, 0, 320], [0, focal, 240], [0, 0, 1]], 'dist': [-focal/10000, 0, 0, 0, 0]})
        return cfg

    @patch('media_gateway.registry', return_value={'cameras':['cam888']})
    @patch('cv2.VideoCapture')
    @patch('camera_manager.ready', return_value=False)
    def test_offline_relay_explains_failure_before_decoding(self, ready, capture, _registry):
        r = self.routes
        r.manager = Mock()
        cfg = dict(url='rtsp://127.0.0.1:18554/cam888', device_id='cam888')
        r.manager.snapshot.return_value = dict(devices=[dict(id='cam888', online=False, reason='相机认证失败（401）')])
        with self.assertRaisesRegex(ValueError, '401'):
            r.probe(cfg)
        r.manager.snapshot.return_value = dict(error='独立媒体网关未在线')
        with self.assertRaisesRegex(ValueError, '网关未在线'):
            r.probe(cfg)
        r.manager.snapshot.return_value = dict(devices=[])
        with patch('route_service.time.monotonic', side_effect=[0, 5]), self.assertRaisesRegex(ValueError, '主码流未就绪'):
            r.probe(cfg)
        capture.assert_not_called()

    @patch('media_gateway.registry', return_value={'cameras':['cam888']})
    @patch('cv2.VideoCapture')
    @patch('camera_manager.ready', side_effect=[False, True, True, True])
    def test_relay_warmup_and_decode_error(self, ready, capture, _registry):
        import numpy as np
        cfg = dict(url='rtsp://127.0.0.1:18554/cam888', device_id='cam888')
        cap = capture.return_value
        cap.read.side_effect = [(True, np.zeros((200,320,3), dtype=np.uint8)), (False, None)]
        cap.get.return_value = 0
        with patch('route_service.time.sleep') as sleep:
            self.assertEqual(self.routes.probe(cfg, False)['width'], 320)
            sleep.assert_called_once()
        self.assertEqual(capture.call_args.args[0], cfg['url'])
        with self.assertRaisesRegex(ValueError, '未解码出首帧'):
            self.routes.probe(cfg, False)
        self.assertEqual(cap.release.call_count, 2)

    @patch('media_gateway.registry', return_value={'cameras':['cam888']})
    def test_gateway_display_name_survives_removal_until_connection_deleted(self, _registry):
        r = self.routes
        r.manager = Mock()
        r.dispatch('camera-change', dict(action='add', id='cam888', name='1号相机'))
        self.assertEqual(r.catalogue()['gateways'][0]['name'], '1号相机')
        cfg = dict(r.template(r.cameras['localvideo']), id='cam888', name='方阵 A 西侧',
                   device_id='cam888', url='rtsp://127.0.0.1:18554/cam888')
        r.publish(cfg, 0)
        self.assertEqual(r.display_names()[1], {'cam888':'方阵 A 西侧'})
        r.archive('cam888', 1)
        self.assertEqual(r.catalogue()['gateways'][0]['name'], '方阵 A 西侧')
        r.dispatch('camera-change', dict(action='delete', id='cam888'))
        self.assertEqual(r.display_names()[1], {})

    def test_task_mismatch_never_launches_or_reuses_wrong_task(self):
        r = self.routes
        data = dict(id='localvideo', version=1, request='test1', task='pole')
        with patch.object(r, 'probe') as probe, patch.object(r, 'launch') as launch:
            with self.assertRaisesRegex(ValueError, '不匹配'):
                r.dispatch('start', data)
            with connection(r.db) as db:
                db.execute("INSERT INTO runs(id,route,version,task,status,started,request) VALUES('run','localvideo',1,'marker','running',1,'test1')")
            with self.assertRaisesRegex(ValueError, '不匹配'):
                r.dispatch('start', data)
            self.assertEqual(r.dispatch('start', dict(data, task='marker')), {'id': 'run'})
            probe.assert_not_called()
            launch.assert_not_called()
        for action in ('start', 'start-videos', 'stop-videos'):
            for task in ('', 'wrong', None):
                with self.assertRaisesRegex(ValueError, '任务类型'):
                    r.dispatch(action, dict(data, task=task))

    def test_batch_filter_uses_published_task_for_start_and_actual_task_for_stop(self):
        r = self.routes
        with connection(r.db) as db:
            for cid, task, url in [('a','pole','a.mp4'),('b','marker','b.mp4'),('c','pole','@configured')]:
                db.execute('INSERT INTO routes VALUES(?,?,?,?)', (cid, 1, dump(dict(r.template(), id=cid, task=task, url=url)), 1))
        with patch.object(r, 'start', return_value={'id':'new'}) as start:
            for task, cid in [('pole','a'), ('marker','b')]:
                self.assertEqual(r.dispatch('start-videos', {'task':task})['submitted'], [cid])
                self.assertEqual(start.call_args.kwargs['task'], task)
        with connection(r.db) as db:
            for cid, task in [('a','pole'), ('b','marker'), ('c','pole')]:
                db.execute('INSERT INTO runs(id,route,version,task,status,started) VALUES(?,?,1,?,?,1)', (cid,cid,task,'running'))
            db.execute("INSERT INTO routes VALUES('a',2,?,2)", (dump(dict(r.template(), id='a',task='marker', url='a.mp4')),))
        with patch.object(r, 'stop') as stop:
            self.assertEqual(r.dispatch('stop-videos', {'task':'pole'})['submitted'], ['a'])
            stop.assert_called_once_with('a')

    def test_shared_parameters_preserve_calibration_and_run_history(self):
        r = self.routes
        first = self.pole_config('cam123', '1号方阵01号相机')
        second = self.pole_config('cam456', '2号方阵01号相机', 920)
        info = dict(width=640, height=480, fps=20)
        with patch('route_service.ROOT', self.home), patch.object(r, 'probe', return_value=info), patch.object(r, 'launch'):
            for cfg in (first, second):
                self.assertEqual(r.publish(cfg, 0), {'version':1})
            with self.assertRaisesRegex(ValueError, '显示名称已存在'):
                r.publish(dict(second, name=first['name']), 1)
            initial = r.start('cam123',1,'old',True,task='pole')['id']
            old_yaml = (self.home / initial / 'config.yaml').read_bytes()
            params = r.catalogue()['parameters']
            params.update(pole_confidence=0.61, marker_confidence=0.72)
            params['pole']['alarm']['total_deg'] = 7
            params['marker']['calibration']['real_diameter_mm'] = 121
            params['static']['design_temperature_c'] = 28
            save = dict(revision=0, parameters=params)
            self.assertEqual(r.dispatch('save-parameters', save), {'revision':1,'updated':3})
            with self.assertRaisesRegex(ValueError, '已更新'):
                r.dispatch('save-parameters', save)
            self.assertEqual(r.dispatch('save-parameters', dict(save,revision=1))['updated'], 0)
            self.assertEqual(r.publish(dict(second,name='二区立柱'), 2), {'version':3})
            run = r.start('cam456',3,'new',True,task='pole')['id']
            cfg = read_config(self.home / run / 'config.yaml')
            self.assertEqual(cfg['models']['pole_seg']['confidence'], 0.61)
            self.assertEqual(cfg['pole']['alarm']['total_deg'], 7)
            self.assertEqual(cfg['cameras'][0]['calibration'], second['calibration'])
            self.assertEqual(read_config(self.home / run / 'cable_force.yaml')['static_model']['design_temperature_c'],28)
            self.assertEqual((self.home / initial / 'config.yaml').read_bytes(), old_yaml)
            self.assertEqual({v['name'] for v in r._status()['runs']}, {first['name'], '二区立柱'})
        r = RouteService(self.config, self.home)
        cat = r.catalogue()
        self.assertEqual(cat['parameters'], params)
        self.assertEqual(cat['pending'], [])
        sources = {row['config']['id']: row['config'] for row in cat['routes']}
        for source in sources.values():
            self.assertEqual(source['confidence'], params[source['task']+'_confidence'])
            self.assertEqual(source['marker'], params['marker'])
            self.assertEqual(source['pole'], params['pole'])
        for cfg in (first, second):
            self.assertEqual(sources[cfg['id']]['calibration'], cfg['calibration'])

    def test_per_source_correction_and_uncalibrated_worker(self):
        from utils.config import load_config, _validate_cameras
        from pole_tilt_monitor.worker import PoleCameraSession
        r = self.routes
        raw = dict(r.catalogue()['template'], id='raw', name='未标定', url='recording.mp4', calibration={})
        self.assertIs(raw['undistort'], False)
        other = self.pole_config('lens', '已标定')
        with patch('route_service.ROOT', self.home), patch.object(r,'probe',return_value=dict(width=640,height=480,fps=25)), patch.object(r,'launch'):
            r.publish(raw, 0)
            r.publish(other, 0)
            params = r.catalogue()['parameters']
            params['pole']['alarm']['total_deg'] = 3
            r.save_parameters(dict(revision=0,parameters=params))
            rows = {a['config']['id']:a for a in r.catalogue()['routes']}
            self.assertNotIn('calibration_error', rows['raw'])
            self.assertTrue(rows['lens']['config']['undistort'])
            self.assertFalse(rows['raw']['config']['undistort'])
            r.save_task(dict(route='raw',task='pole',version=2))
            rid = r.start('raw',2,'rawtest',True)['id']
            cfg = load_config(self.home / rid / 'config.yaml')
            cam = cfg['cameras'][0]
            self.assertNotIn('calibration',cam)
            with patch('pole_tilt_monitor.worker.make_byte_tracker'):
                session = PoleCameraSession(cam,{},cfg['pole'],cfg['runtime']['init']['anchor'],cfg['runtime'],False,Mock(),'test')
                self.assertIsNone(session.monitor.K)
            with self.assertRaisesRegex(ValueError,'calibration'):
                _validate_cameras(dict(cameras=[cam],pole={'measurement':{'mode':'world_3d'}}))
            with self.assertRaisesRegex(ValueError,'内参'):
                r.publish(dict(raw,undistort=True),2)
            params['pole']['measurement']['mode']='world_3d'
            params['undistort']=False
            r.save_parameters(dict(revision=1,parameters=params))
            rows = {a['config']['id']:a for a in r.catalogue()['routes']}
            self.assertIn('calibration_error',rows['raw'])
            self.assertFalse(rows['lens']['config']['undistort'])
            params['pole']['measurement']['mode']='image_relative'
            r.save_parameters(dict(revision=2,parameters=params))
            rows = {a['config']['id']:a for a in r.catalogue()['routes']}
            self.assertTrue(rows['lens']['config']['undistort'])
            self.assertFalse(rows['raw']['config']['undistort'])

    def test_source_correction_toggle_preserves_calibration_for_camera_and_file(self):
        import numpy as np
        from utils.config import camera_undistort
        r = self.routes
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch('route_service.ROOT', self.home), patch('cv2.VideoCapture') as capture, \
                patch('cv2.undistort', return_value=frame) as correct:
            capture.return_value.read.return_value = (True, frame)
            capture.return_value.get.return_value = 25
            for source in (self.pole_config('video', '立柱视频'),
                           dict(self.pole_config('camera', '立柱摄像头'),
                                url='rtsp://192.0.2.10/live', device_id='camera')):
                with self.subTest(source=source['id']):
                    calibration = source['calibration']
                    version = 0
                    for enabled in (True, False, True):
                        version += 1
                        r.publish(dict(source, undistort=enabled), version - 1)
                        saved = next(row['config'] for row in r.catalogue()['routes']
                                     if row['config']['id'] == source['id'])
                        self.assertIs(saved['undistort'], enabled)
                        self.assertEqual(saved['calibration'], calibration)
                        runtime = r.camera(saved, r.source(saved))
                        self.assertIs(camera_undistort(runtime, 'image_relative'), enabled)
                        self.assertEqual('calibration' in runtime, enabled)
                        correct.reset_mock()
                        self.assertEqual('corrected' in r.dispatch('test', {'config': saved}), enabled)
                        self.assertEqual(correct.call_count, int(enabled))

    def test_filter_switch_changes_both_measurement_and_alarm_input(self):
        import numpy as np
        from pole_tilt_monitor.worker import _build_pole_monitor
        from utils.result_store import ResultStore
        from utils.persist import write_calibration_yaml
        path = write_calibration_yaml(self.home/'cal.yaml',self.pole_config('x','x')['calibration'])
        for relative in (True,False):
            for enabled in (True,False):
                monitor = _build_pole_monitor(None if relative else path,{},dict(frames=1,relative_frames=1),
                                              dict(enabled=enabled,alpha=.25),relative)
                def measurement(angle):
                    return dict(top=np.array([100*np.tan(np.radians(angle)),0.]),bottom=np.array([0.,100.]),
                                quality=1.,valid=True,lr=angle,fb=0,total=angle,dx=0,dy=0,dh=0,status='OK')
                monitor.measure=measurement
                monitor.process('P1',0)
                value=monitor.process('P1',4)['delta_lr']
                self.assertAlmostEqual(value,1 if enabled else 4)
                store=ResultStore.__new__(ResultStore)
                store.cfg={'pole':{'alarm':dict(left_right_deg=2,front_back_deg=2,total_deg=2.5)}}
                store.db=Mock()
                store.rid='fixture'
                hits=store._evaluate('measurement','cam','P1',dict(status='OK',delta_lr_deg=value))
                self.assertEqual(bool(hits),not enabled)

    def test_invalid_parameters_and_missing_calibration(self):
        r = self.routes
        params = r.catalogue()['parameters']
        with self.assertRaisesRegex(ValueError, '置信度'):
            r.save_parameters(dict(revision=0,parameters=dict(params,marker_confidence=2)))
        with patch.object(r, 'files', return_value=['recording.mp4']):
            for key, invalid in [('K', [[1]]), ('dist', [None]*5), ('dist', [])]:
                cfg = self.pole_config('newcam','测试')
                cfg['calibration'][key] = invalid
                with self.assertRaisesRegex(ValueError, '内参|畸变'):
                    r.publish(cfg, 0)
            cfg = self.pole_config('newcam','测试')
            r.publish(dict(cfg,enabled=False), 0)
            params['pole']['measurement']['mode'] = 'world_3d'
            params['undistort'] = False
            r.save_parameters(dict(revision=0, parameters=params))
            self.assertIn('外参 R', next(x for x in r.catalogue()['routes'] if x['config']['id']=='newcam')['calibration_error'])
            with self.assertRaisesRegex(ValueError, '外参 R'):
                r.publish(cfg, 2)

    def test_existing_source_can_add_location_without_renaming(self):
        r = self.routes
        cfg = r.template(r.cameras['localvideo'])
        cfg.pop('location')
        with connection(r.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='localvideo'", (dump(cfg),))
        old = r.catalogue()['routes'][0]['config']
        self.assertEqual(old['location'], '')
        with patch.object(r, 'files', return_value=['recording.mp4']):
            r.publish(dict(old, location='北区 2 号方阵第 3 排'), 1)
        self.assertEqual(r.catalogue()['routes'][0]['config']['location'], '北区 2 号方阵第 3 排')
        with connection(r.db) as db:
            self.assertEqual(db.execute("SELECT config FROM routes WHERE id='localvideo' AND version=1").fetchone()[0], dump(cfg))

    def test_legacy_parameter_difference_requires_review(self):
        r = self.routes
        legacy = dict(r.template(r.cameras['localvideo']), enabled=True, confidence=0.123)
        with connection(r.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='localvideo'", (dump(legacy),))
        cat = r.catalogue()
        self.assertEqual(cat['pending'], ['localvideo'])
        with self.assertRaisesRegex(ValueError, '旧参数'):
            r.start('localvideo',1,'test')
        r.save_parameters(dict(revision=0,parameters=cat['parameters']))
        self.assertEqual(r.catalogue()['pending'], [])

    def test_add_and_remove_video_keep_history_and_disk(self):
        r = self.routes
        new = dict(r.template(r.cameras['localvideo']), id='another', name='Test')
        with patch.object(r, 'files', return_value=['recording.mp4']):
            self.assertEqual(r.dispatch('publish', dict(config=new, version=0)), {'version': 1})
        with connection(r.db) as db:
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES('run','localvideo',1,'marker','running',1)")
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES('run','alarm',1,'{}')")
        for version, reason in [(2, '已更新'), (1, '先停止')]:
            with self.assertRaisesRegex(ValueError, reason):
                r.dispatch('archive', dict(id='localvideo', version=version))
        with connection(r.db) as db:
            db.execute("UPDATE runs SET status='completed',ended=2 WHERE id='run'")
        r.dispatch('archive', dict(id='localvideo', version=1))
        r = RouteService(self.config, self.home)
        self.assertEqual([v['config']['id'] for v in r.catalogue()['routes']], ['another'])
        with self.assertRaisesRegex(ValueError, '已移除'):
            r.start('localvideo', 1, 'request')
        with self.assertRaisesRegex(ValueError, '新的路线编号'):
            r.publish(r.template(r.cameras['localvideo']), 0)
        self.assertIn('localvideo', r.latest())
        self.assertEqual(self.video.read_bytes(), b'fixture')
        with connection(r.db) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM routes WHERE id='localvideo'").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM results WHERE run='run'").fetchone()[0], 1)

    def test_batch_start_only_published_enabled_idle_video_routes(self):
        r = self.routes
        config = r.template(r.cameras['localvideo'])
        with connection(r.db) as db:
            for cid, url in [('bad','missing.mp4'), ('good','recording.mp4'),
                             ('running','recording.mp4'), ('live','@configured')]:
                db.execute('INSERT INTO routes VALUES(?,?,?,?)', (cid, 1, dump(dict(config, id=cid, enabled=True, url=url)), 1))
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES('run','running',1,'marker','running',1)")
        with patch.object(r, 'start', side_effect=[ValueError('无视频'), {'id':'new'}]) as start:
            report = r.dispatch('start-videos', {})
        self.assertEqual(report, dict(submitted=['good'], skipped=['localvideo', 'running'],
                                      failed=[dict(id='bad', error='无视频')]))
        self.assertEqual([call.args[:2] for call in start.call_args_list], [('bad',1), ('good',1)])
        for call in start.call_args_list:
            self.assertFalse(call.args[3])  # No automatic baseline creation.

    def test_batch_stop_only_active_file_runs_using_original_source(self):
        r = self.routes
        config = r.template(r.cameras['localvideo'])
        with connection(r.db) as db:
            db.execute("INSERT INTO routes VALUES('localvideo',2,?,2)", (dump(dict(config, url='@configured')),))
            db.execute("INSERT INTO routes VALUES('live',1,?,1)", (dump(dict(config, url='rtsp://localhost/live')),))
            for rid, cid, status in [('done','localvideo','completed'), ('old','localvideo','running'), ('rtsp','live','running')]:
                db.execute('INSERT INTO runs(id,route,version,task,status,started) VALUES(?,?,1,?,?,1)', (rid,cid,'marker',status))
        with patch.object(r, 'stop') as stop:
            self.assertEqual(r.dispatch('stop-videos', {}), dict(submitted=['localvideo'], skipped=[], failed=[]))
        stop.assert_called_once_with('old')

    def test_publish_updates_one_route_and_keeps_prior_config_snapshot(self):
        r = self.routes
        with connection(r.db) as db:
            original = r.published(db)[0]
        config = dict(r.template(r.cameras['localvideo']), name='更新后的显示名称')
        with patch.object(r, 'files', return_value=['recording.mp4']):
            self.assertEqual(r.dispatch('publish', dict(config=config, version=1)), {'version':2})
            self.assertEqual(r.dispatch('publish', dict(config=config, version=2)), {'version':2})
        published = r.catalogue()['routes']
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0]['config'], config)
        with connection(r.db) as db:
            self.assertEqual(db.execute('SELECT config FROM routes WHERE id=? AND version=1', ('localvideo',)).fetchone()[0], original['config'])

    def test_video_worker_restores_manual_zero_after_restart(self):
        import numpy as np
        from route_service import finish_run
        from pole_tilt_monitor.worker import PoleCameraSession
        from utils.config import load_config

        def worker(rid):
            cfg = load_config(self.home / rid / 'config.yaml')
            runtime = cfg['runtime']
            return PoleCameraSession(cfg['cameras'][0], {}, cfg['pole'], runtime['init']['anchor'],
                                     runtime, False, Mock(), 'test')

        r = self.routes
        source = dict(r.catalogue()['template'], id='pole1', name='立柱视频', url=self.video.name, calibration={}, expected_count=1)
        with patch('route_service.ROOT',self.home), patch('pole_tilt_monitor.worker.make_byte_tracker'), \
                patch.object(r,'probe',return_value=dict(width=640,height=480,fps=25)), patch.object(r,'launch'):
            r.publish(source,0)
            plan = r.save_task(dict(route='pole1',task='pole',version=1))
            item = dict(id=plan['id'],version=1,request='manual')
            self.assertEqual(r.dispatch('initialize-tasks',dict(items=[item],confirmed=True))['submitted'],[plan['id']])
            original = r.latest()['pole1']['id']
            first = worker(original)
            first.handle_init([dict(box=[10,10,60,200])],0)
            zero = [31.,14.,30.,190.,.325]
            first.monitor.baseline['P1'] = np.array(zero)
            first.maybe_persist_baseline('P1',.98,np.zeros((480,640,3),dtype=np.uint8))
            with connection(r.db) as db:
                db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')",(original,))
                finish_run(db,self.home/original,'completed',2)
            result = r.dispatch('start-tasks',dict(items=[dict(item,request='ordinary')]))
            self.assertEqual(result['submitted'],[plan['id']])
            restored = worker(r.latest()['pole1']['id'])
            self.assertTrue(restored.restore_only)
            restored.handle_init([dict(box=[99,12,125,201])],0)
            self.assertTrue(restored.anchors.loaded_from_disk)
            np.testing.assert_array_equal(restored.monitor.baseline['P1'],zero)
            self.assertEqual(first.state_path.read_bytes(),restored.state_path.read_bytes())

    def test_two_video_starts_do_not_create_new_config_revisions(self):
        r = self.routes
        cfg = dict(r.template(r.cameras['localvideo']), enabled=True)
        with connection(r.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='localvideo'", (dump(cfg),))
        with patch.object(r, 'validate', return_value=str(self.video)), \
                patch.object(r, 'probe', return_value=dict(width=640, height=480, fps=20)), patch.object(r, 'launch'):
            self.assertIn('没有匹配的底库', r.dispatch('start-videos', {})['failed'][0]['error'])
            for i in range(2):
                self.assertIn('id', r.start('localvideo',1,'manual'+str(i),True))
                with connection(r.db) as db:
                    db.execute("UPDATE runs SET status='completed',ended=? WHERE ended IS NULL", (i + 1,))
        with connection(r.db) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM runs WHERE route='localvideo'").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM routes WHERE id='localvideo'").fetchone()[0], 1)

    def test_no_camera_change_while_active_or_referenced(self):
        r = self.routes
        r.manager = Mock()
        cfg = dict(r.template(r.cameras['localvideo']), url='rtsp://localhost:18554/cam64')
        with connection(r.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='localvideo'", (dump(cfg),))
        data = dict(id='cam64', action='delete')
        with self.assertRaisesRegex(ValueError, '引用'):
            r.dispatch('camera-change', data)
        r.dispatch('archive', dict(id='localvideo', version=1))
        with connection(r.db) as db:
            db.execute("INSERT INTO runs(id,route,version,status) VALUES('other','other',1,'stopping')")
        with self.assertRaisesRegex(ValueError, '先停止'):
            r.dispatch('camera-change', data)
        r.manager.change.assert_not_called()
        with connection(r.db) as db:
            db.execute("UPDATE runs SET status='stopped' WHERE id='other'")
        r.dispatch('camera-change', data)
        r.manager.change.assert_called_once_with(data)

    def test_new_analysis_blocked_while_gateway_applies(self):
        self.routes.manager = ExternalCameraManager(self.home)
        self.routes.manager.mailbox.claimed.touch()
        for action in ('start', 'publish'):
            with self.assertRaisesRegex(ValueError, '网关正在变更'):
                self.routes.dispatch(action, {})

    def test_saved_plans_are_reusable_independent_of_history(self):
        r = self.routes
        self.enterContext(patch('route_service.ROOT', self.home))
        probe = self.enterContext(patch.object(r,'probe',return_value=dict(width=640,height=480,fps=20)))
        launch = self.enterContext(patch.object(r,'launch'))
        for cid in ['first','second','extra']:
            r.publish(self.pole_config(cid, cid), 0)
        probe.reset_mock()
        plans = [r.dispatch('save-task',dict(route=cid,task='pole',version=1,name='分析'+cid))
                 for cid in ['first','second']]
        self.assertEqual(r._status()['runs'], [])
        probe.assert_not_called()
        launch.assert_not_called()
        for override, msg in [({},'已有任务'), ({'task':'marker'},'不匹配'), ({'version':2},'已更新'),
                              ({'route':'localvideo','task':'marker'},'停用')]:
            with self.assertRaisesRegex(ValueError,msg):
                r.dispatch('save-task',dict(route='first',task='pole',version=1)|override)
        with patch('route_service.ROOT', ROOT):
            self.assertEqual(RouteService(self.config,self.home).catalogue()['tasks'], plans)
        a,b = [dict(id=p['id'],version=1,request=p['route']) for p in plans]
        start = lambda items:r.dispatch('start-tasks',{'items':items})
        stop = lambda items:r.dispatch('stop-tasks',{'items':items})
        for invalid in [[],[a,a],[a,dict(b,request='first')],[a,dict(b,create_baseline=True)]]:
            with self.assertRaises(ValueError):
                start(invalid)
        self.assertEqual(start([a])['requires_baseline'], [a['id']])
        initialize = lambda items:r.dispatch('initialize-tasks',dict(items=items,confirmed=True))
        self.assertEqual(initialize([a])['submitted'], [a['id']])
        self.assertEqual(list(r.latest()), ['first'])
        report = initialize([a,b,dict(id='gone',version=1,request='gone')])
        self.assertEqual(report['skipped'],[a['id']])
        self.assertEqual(report['submitted'],[b['id']])
        self.assertEqual(report['failed'][0]['id'],'gone')
        self.assertEqual(launch.call_count,2)
        self.assertEqual(set(r.latest()),{'first','second'})
        with self.assertRaisesRegex(ValueError, '先停止'):
            r.dispatch('remove-task',plans[0])
        self.assertEqual(stop([dict(id=a['id'],run='stale')])['skipped'],[a['id']])
        old=r.latest()['first']['id']
        self.assertEqual(stop([dict(id=a['id'],run=old)])['submitted'],[a['id']])
        self.assertEqual(r.latest()['first']['status'],'stopping')
        with connection(r.db) as db:
            db.execute("UPDATE runs SET status='stopped',ended=1")
        r.publish(self.pole_config('first','新位置'),1)
        self.assertTrue(start([dict(a,request='stale')])['failed'])
        self.assertTrue(initialize([dict(a,request='again',version=2)])['submitted'])
        self.assertEqual(r.latest(old)['first']['config']['name'],'first')
        self.assertEqual(r.latest()['first']['config']['name'],'新位置')
        with connection(r.db) as db:
            db.execute("UPDATE runs SET status='completed',ended=2")
        r.dispatch('remove-task',plans[0])
        self.assertIn('first',r.latest())
        self.assertEqual(r.dispatch('clear-all-runs',dict(confirmed=True))['cleared'],3)
        self.assertEqual(r.latest(old),{})
        self.assertEqual(r.catalogue()['tasks'],plans[1:])
        r.archive('second',1)
        self.assertFalse(r.catalogue()['tasks'])

    def test_task_initial_baseline_confirmation_is_per_source(self):
        r=self.routes
        with patch('route_service.ROOT',self.home), patch.object(r,'probe',return_value=dict(width=640,height=480,fps=20)):
            r.publish(self.pole_config('first','一号'),0)
        plan=r.dispatch('save-task',dict(route='first',task='pole',version=1))
        item=dict(id=plan['id'],version=1,request='one')
        with patch.object(r,'start',side_effect=[{'requires_baseline':True},{'id':'new'}]) as start:
            self.assertEqual(r.run_tasks([item],True)['requires_baseline'],[plan['id']])
            with self.assertRaisesRegex(ValueError,'普通启动不能初始化'):
                r.dispatch('start-tasks',dict(items=[dict(item,create_baseline=True)]))
            with self.assertRaisesRegex(ValueError,'普通启动不能初始化'):
                r.dispatch('start',dict(create_baseline=True))
            with self.assertRaisesRegex(ValueError,'请确认'):
                r.dispatch('initialize-tasks',dict(items=[item]))
            self.assertEqual(r.dispatch('initialize-tasks',dict(items=[item],confirmed=True))['submitted'],[plan['id']])
            self.assertEqual([c.args for c in start.call_args_list],[('first',1,'one',False),('first',1,'one',True)])

    def test_preview_uses_saved_source_version_and_bounded_ranges(self):
        import dashboard
        r=self.routes
        app=dashboard.Handler(self.home,None,None,'','')
        app.routes=r
        self.video.write_bytes(b'12345678'*100000)
        with patch('route_service.ROOT',self.home), patch('dashboard.Path.cwd',return_value=self.home):
            def read(version, byte_range, status):
                return app({'PATH_INFO':f'/api/source-video/localvideo/{version}','HTTP_RANGE':byte_range},
                           lambda code,h:self.assertEqual(code,status))
            self.assertEqual(b''.join(read(1,'bytes=1-3','206 Partial Content')),b'234')
            self.assertEqual(b''.join(read(1,'bytes=-2','206 Partial Content')),b'78')
            self.assertLessEqual(max(map(len,read(1,'bytes=0-','206 Partial Content'))),256*1024)
            self.assertEqual(b''.join(read(1,'bytes=9-2','416 Range Not Satisfiable')), b'')
            read(2,None,'404 Not Found')
            r.archive('localvideo',1)
            read(1,None,'404 Not Found')
            self.assertFalse(r.latest())

    def test_saved_init_and_marker_template_images(self):
        from route_service import finish_run
        r=self.routes
        rid='b'*32
        key='c'*64
        folder=self.home/rid
        init=folder/'output/marker/localvideo/init'
        init.mkdir(parents=True)
        for name in ('init_frame.jpg','init_original.png','ecc_fixed_M1.npy','ecc_fixed_M1.png','ecc_fixed.json'):
            (init/name).write_bytes(name.encode())
        (init/'init_state.json').write_text(dump({'targets':[{'pid':'M1','baseline':{'center':[4,2]}}]}))
        with connection(r.db) as db:
            db.execute("INSERT INTO runs(id,route,task,version,baseline,status,started,note) VALUES(?,'localvideo','marker',1,?,'running',0,'首次建库')",(rid,key))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'displacement',0,'{}')",(rid,))
            finish_run(db,folder,'completed',1)
        self.assertEqual(r.latest()['localvideo']['asset_count'],6)
        for name in ('init_original.png','ecc_fixed_M1.png'):
            self.assertEqual(r.image(rid,name),name.encode())
        for name in ('ecc_fixed_M1.npy','../init_original.png','other.png'):
            with self.assertRaises(ValueError):
                r.image(rid,name)
        r.clear_run(rid,True)
        with self.assertRaises(ValueError):
            r.image(rid,'init_original.png')
        with connection(r.db) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM assets').fetchone()[0],6)
        import dashboard
        self.assertEqual(r.latest(),{})
        row=dashboard._baseline_library(r,'marker')['marker']['cams'][key]
        self.assertEqual(row['saved_init']['targets'][0]['template_url'],f'/api/baseline-image/{key}/ecc_fixed_M1.png')
        self.assertEqual(r.baseline_image(key,'ecc_fixed_M1.png'),b'ecc_fixed_M1.png')
        for name in ('ecc_fixed_M1.npy','init_state.json','analysis.jpg','../init_frame.jpg'):
            with self.assertRaises(ValueError):
                r.baseline_image(key,name)
        with connection(r.db) as db:
            db.execute("UPDATE assets SET checksum='corrupt' WHERE name='init_frame.jpg'")
        with self.assertRaisesRegex(ValueError,'校验失败'):
            r.baseline_image(key,'init_frame.jpg')
