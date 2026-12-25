import json
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from route_service import RouteService
from utils.managed_db import connection
from utils import alarm_message, dingtalk_notify as ding


class AlarmTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop('PV_POSTGRES_DSN', None)
        self.config = dict(mode='ding', group='team1', token='x'*64, secret='SEC'+'s'*64,
                           revision='b'*32, bindings={'fixture':dict(name='team1', version=1, revision='b'*32)})
        self.real_current = ding.current
        self.lookup = self.enterContext(patch.object(ding, 'current', return_value=self.config))
        self.send = self.enterContext(patch.object(ding, 'send', return_value='accepted'))
        self.svc = RouteService('config.yaml', self.enterContext(tempfile.TemporaryDirectory()))
        self.run_id = 'a' * 32
        self.img = self.svc.home / self.run_id / 'output' / 'evidence' / 'p1_P1.jpg'
        self.img.parent.mkdir(parents=True)
        payload = dict(pid='P1', ts=1, image=self.img.name, t0=None, t1=None,
                       hits=[dict(label='偏角', value=4, limit=3)])
        with connection(self.svc.db) as db:
            db.execute("INSERT INTO routes VALUES('fixture',1,?,1)", (json.dumps(dict(url='@configured')),))
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES(?,'fixture',1,'pole','running',1)", (self.run_id,))
            db.execute("INSERT INTO results VALUES(1,?,'alarm',1,?)", (self.run_id, json.dumps(payload)))

    def act(self, action, **kw):
        data = dict(id='run-1', run=self.run_id, action=action, confirmed=True, confirmed_details=True, group='team1', revision='b'*32)
        return self.svc.dispatch('alarm-action', {**data, **kw})['status']

    def assert_sent(self, config, *, replay, image_url=None):
        self.send.assert_called_once()
        target, notice = self.send.call_args.args
        self.assertEqual(target, config)
        self.assertEqual(self.send.call_args.kwargs, dict(image_url=image_url))
        self.assertEqual(notice.replay, replay)
        self.assertNotRegex(notice.text(bool(image_url)), r'告警编号|按编号|run-\d+')
        return notice

    def test_real_alarm_preview_and_delivery_use_original_measurements(self):
        cfg = dict(name='1号方阵01号相机', location='北区第 3 排', view='东侧', url='@configured')
        event = dict(pid='P1', ts=42.5, image=self.img.name, t0=None, t1=None,
                     hits=[dict(metric='delta_lr_deg', label='左右倾角', value=-3.2, limit=2),
                           dict(metric='delta_total_deg', label='总倾角', value=3.3, limit=3)])
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(cfg),))
            db.execute("INSERT INTO routes VALUES('fixture',2,?,2)", (json.dumps(dict(cfg, name='新位置')),))
            db.execute('UPDATE results SET payload=? WHERE id=1', (json.dumps(event),))
            db.execute("INSERT INTO results VALUES(2,?,'measurement',42.5,'{}')", (self.run_id,))
            db.execute("INSERT INTO managed_alarm_jobs VALUES(2,?,'measurement','fixture','P1',1,1767225600,1)", (self.run_id,))
        self.image()
        self.act('ack')
        record = self.svc.records()[0]
        self.assertEqual(record['severity'], '较高')
        self.assertEqual(record['alarm_time'], '2026-01-01 08:00:00')
        self.act('notify', name='伪造名称', hits=[], severity='一般')
        notice = self.assert_sent(self.config, replay=False)
        text = notice.message(None)['text']['content']
        self.assertEqual(record['notify_preview'], text)
        self.assertFalse(self.svc.records()[0]['notify_preview'])
        for line in ['1号方阵01号相机','北区第 3 排 · 东侧 · 立柱 P1','立柱分析','左右倾角变化：-3.2°','总倾角变化：3.3°',
                     '阈值 2°，超出 60.0%', '北京时间','严重程度：较高','本条未附图']:
            self.assertIn(line, text)
        for private in ('新位置','伪造名称','@configured',self.run_id,self.config['secret']):
            self.assertNotIn(private, text)

    def test_video_marker_uses_snapshot_span_and_period(self):
        self.config['image_origin'] = 'https://images.example.com'
        cfg = dict(name='方阵02复查', url='private/xxx.mp4', spans=[dict(id='S2',low='M3',high='M4')])
        event = dict(pid='M4', ts=120, image=self.img.name, t0=90, t1=120,
                     hits=[dict(metric='amplitude_mm', label='振幅', value=21, limit=10),
                           dict(metric='deflection_mm', label='挠度', value=18, limit=15)])
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(cfg),))
            db.execute("UPDATE runs SET task='marker' WHERE id=?", (self.run_id,))
            db.execute('UPDATE results SET payload=? WHERE id=1', (json.dumps(event),))
        self.image()
        self.act('ack')
        record = self.svc.records()[0]
        self.assertEqual(record['level'], 3)
        url = 'https://images.example.com/evidence'
        with patch.object(ding.dingtalk_images, 'publish', return_value=url):
            self.act('notify', confirmed_image=True)
        notice = self.assert_sent(self.config, replay=True, image_url=url)
        self.assertEqual(record['notify_preview'], notice.text(True))
        message = notice.message(url)['markdown']
        self.assertIn('视频回放 · 非实时', message['title'])
        for line in ('方阵02复查', '跨段 S2 高侧 · 靶标 M4', '支架分析', '00:01:30–00:02:00', '窗内代表帧',
                     '支架振幅、挠度超限', '严重', '21 mm', '18 mm', '历史记录未保存判警时间', f'![回放证据图]({url})'):
            self.assertIn(line, message['text'])
        self.assertNotIn('private/', message['text'])
        self.assertNotIn('1970-', message['text'])

    def test_order_and_immutable_resolution(self):
        for args in [dict(run='other'), dict(id='run-9999999999999999999'), dict(note=123)]:
            with self.assertRaises(ValueError):
                self.act('ack', **args)
        with self.assertRaises(ValueError):
            self.act('resolve', note='检查完成')
        self.act('ack')
        self.act('ack')
        for note in [' ', 'a'*501, '\0']:
            with self.assertRaises(ValueError):
                self.act('resolve', note=note)
        for _ in range(2):
            self.act('resolve', note='检查完成')
        with self.assertRaises(ValueError):
            self.act('resolve', note='覆盖')
        with self.assertRaises(ValueError):
            self.act('notify')
        self.assertEqual(self.svc.records()[0]['actions']['resolve']['note'], '检查完成')
        self.send.assert_not_called()

    def test_notify_guards(self):
        with self.assertRaises(ValueError):
            self.act('notify')
        self.act('ack')
        with self.assertRaises(ValueError):
            self.act('notify')
        self.img.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            self.act('notify')
        self.image()
        for args in [dict(group='other'), dict(confirmed=1), dict(confirmed_details=False), dict(revision='previous')]:
            with self.assertRaises(ValueError):
                self.act('notify', **args)
        with patch.object(ding, 'current', return_value=None):
            with self.assertRaises(ValueError):
                self.act('notify')
        self.send.assert_not_called()

    def make_replay(self):
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(dict(url='video.mp4')),))

    def test_replay_uses_selected_robot_without_route_binding(self):
        self.make_replay()
        self.image()
        self.lookup.return_value = None
        self.assertFalse(self.svc.records()[0]['can_notify'])
        self.act('ack')
        with self.assertRaises(ValueError):
            self.act('notify')
        settings = self.svc.dispatch('notification-settings', {})
        self.assertNotIn('routes', settings)
        saved = self.svc.dispatch('notification-save', dict(mode='ding', revision='',
            new_robot=dict(group='team1', name='回放机器人', webhook='https://oapi.dingtalk.com/robot/send?access_token='+'x'*64,
            secret='SEC'+'s'*64)))
        config = self.real_current(self.svc.home)
        self.lookup.return_value = config
        record = self.svc.records()[0]
        self.assertEqual(record['source'], '文件回放')
        self.assertTrue(record['can_notify'])
        self.send.assert_not_called()
        with self.assertRaises(ValueError):
            self.act('notify', revision=saved['revision'], confirmed=False)
        for _ in range(2):
            self.assertEqual(self.act('notify', revision=saved['revision']), 'accepted')
        self.assert_sent(config, replay=True)

    def test_old_and_archived_replay_remains_notifiable(self):
        self.make_replay()
        self.image()
        self.act('ack')
        with connection(self.svc.db) as db:
            db.execute("INSERT INTO routes VALUES('fixture',2,?,2)", (json.dumps(dict(url='other.mp4')),))
        self.assertTrue(self.svc.records()[0]['can_notify'])
        with connection(self.svc.db) as db:
            db.execute("INSERT INTO archived_routes VALUES('fixture',3)")
        self.assertTrue(self.svc.records()[0]['can_notify'])
        self.assertEqual(self.act('notify'), 'accepted')
        self.assert_sent(self.config, replay=True)

    def image(self):
        self.img.write_bytes(cv2.imencode('.jpg', np.zeros((8, 8, 3), np.uint8))[1].tobytes())

    def test_notify_once(self):
        self.image()
        self.act('ack')
        for _ in range(2):
            self.assertEqual(self.act('notify'), 'accepted')
        self.send.assert_called_once()
        self.assertEqual(self.svc.records()[0]['actions']['recipient']['note'], 'team1')
        self.assert_sent(self.config, replay=False)

    def test_notify_with_evidence_requires_explicit_consent(self):
        self.image()
        self.act('ack')
        self.config['image_origin'] = 'https://images.example.com'
        self.assertTrue(self.svc.records()[0]['notify_image'])
        with self.assertRaisesRegex(ValueError, '明确确认'):
            self.act('notify')
        with patch.object(ding.dingtalk_images, 'publish', side_effect=ValueError('not ready')):
            with self.assertRaisesRegex(ValueError, 'not ready'):
                self.act('notify', confirmed_image=True)
        self.send.assert_not_called()
        self.assertNotIn('notify', self.svc.records()[0]['actions'])
        with patch.object(ding.dingtalk_images, 'publish', return_value='https://images.example.com/image') as publish:
            for _ in range(2):
                self.assertEqual(self.act('notify', confirmed_image=True), 'accepted')
        publish.assert_called_once()
        self.assertTrue(publish.call_args.args[2].startswith(b'\xff\xd8'))
        self.assert_sent(self.config, replay=False, image_url='https://images.example.com/image')
        self.assertEqual(self.svc.records()[0]['actions']['channel']['note'], '钉钉群（附图）')

    def test_app_alarm_requires_image_consent_and_records_message_failure(self):
        self.image()
        self.act('ack')
        self.config.update(mode='ding_app', image_origin='https://images.example.com')
        row = self.svc.records()[0]
        self.assertTrue(row['notify_image'] and row['notify_hosted'])
        self.assertIn('显示在同一条消息末尾', row['notify_preview'])
        with (patch.object(ding, 'send_app', return_value=('rejected', 'message')) as send_app,
              patch.object(ding.dingtalk_images, 'publish') as publish):
            with self.assertRaisesRegex(ValueError, '明确确认'):
                self.act('notify')
            send_app.assert_not_called()
            for _ in range(2):
                self.assertEqual(self.act('notify', confirmed_image=True), 'rejected')
            send_app.assert_called_once()
            self.assertTrue(send_app.call_args.args[1].startswith(b'\xff\xd8'))
            publish.assert_not_called()
        self.send.assert_not_called()
        self.assertEqual(self.svc.records()[0]['actions']['notify']['note'], 'rejected')

    def test_application_targets_are_individually_selectable_and_audited(self):
        self.lookup.side_effect = self.real_current
        self.image()
        self.act('ack')
        creds = dict(client_id='app-east', client_secret='east-secret', robot_code='east-robot',
                     organization='East', group='Ops', name='Alerts')
        with patch.object(ding, 'protect', side_effect=lambda raw, **_: raw):
            def add(revision, **fields):
                return self.svc.dispatch('notification-save', dict(mode='ding_app', revision=revision,
                                         new_robot={**creds, **fields}))

            person = add('', recipient_type='person', user_id='east-user')
            west = add(person['revision'], organization='West', client_id='app-west', client_secret='west-secret',
                       robot_code='west-robot', recipient_type='group', conversation_id='cidWest')
            east = add(west['revision'], recipient_type='group', conversation_id='cidEast')
            revision = east['revision']
            row = self.svc.records()[0]
            self.assertEqual({(t['organization'], t['recipient_type']) for t in row['notify_targets']},
                             {('East', 'person'), ('East', 'group'), ('West', 'group')})
            packed = json.dumps(row)
            for value in ('east-secret', 'west-secret', 'east-user', 'cidWest', 'cidEast', 'east-robot'):
                self.assertNotIn(value, packed)
            with patch.object(ding, 'send_app', return_value=('accepted', 'message')) as send_app:
                result = self.svc.dispatch('notification-test', dict(revision=revision, confirmed=True,
                                           robot_id=west['robot_id']))
                self.assertEqual(result['status'], 'accepted')
                self.assertEqual(send_app.call_args.args[0]['conversation_id'], 'cidWest')
                self.assertEqual(send_app.call_args.args[0]['client_id'], 'app-west')
                send_app.reset_mock()
                with self.assertRaisesRegex(ValueError, '请选择本条告警'):
                    self.act('notify', group='Ops', revision=revision, confirmed_image=True)
                with self.assertRaisesRegex(ValueError, '通知渠道已变更'):
                    self.act('notify', group='Ops', revision=west['revision'], confirmed_image=True,
                             notify_target=person['robot_id'])
                with self.assertRaisesRegex(ValueError, '通知渠道已变更'):
                    self.act('notify', group='Ops', revision=revision, confirmed_image=True,
                             notify_target='0'*32)
                send_app.assert_not_called()
                for _ in range(2):
                    self.assertEqual(self.act('notify', group='Ops', revision=revision, confirmed_image=True,
                                              notify_target=person['robot_id']), 'accepted')
                send_app.assert_called_once()
                target = send_app.call_args.args[0]
                self.assertEqual((target['client_id'], target['user_id']), ('app-east', 'east-user'))
            self.assertEqual(self.svc.records()[0]['actions']['recipient']['note'], 'East / Ops / Alerts')
            removed = self.svc.dispatch('notification-delete', dict(revision=revision, confirmed=True,
                                        robot_id=east['robot_id']))
            self.assertEqual(removed['mode'], 'ding_app')
            self.assertEqual({t['id'] for t in self.svc.records()[0]['notify_targets']},
                             {person['robot_id'], west['robot_id']})
        self.send.assert_not_called()

    def test_timeout_no_retry(self):
        self.image()
        self.act('ack')
        self.send.side_effect = TimeoutError
        for _ in range(2):
            self.assertEqual(self.act('notify'), 'unknown')
        self.send.assert_called_once()

    @unittest.skipUnless(os.name == 'nt', 'Windows DPAPI')
    def test_settings_lifecycle(self):
        settings = lambda: self.svc.dispatch('notification-settings', {})
        save = lambda x: self.svc.dispatch('notification-save', x)
        test = lambda x: self.svc.dispatch('notification-test', x)
        (self.svc.home / 'wechat.dpapi').write_bytes(b'legacy data ignored')
        self.assertEqual(settings()['mode'], 'off')
        robot = dict(group='值班组', name='机器人一', webhook='https://oapi.dingtalk.com/robot/send?access_token='+'x'*64,
                     secret='SEC'+'s'*64)
        data = dict(mode='ding', revision='', new_robot=robot)
        for invalid in [dict(mode='miao'),
                        dict(new_robot={**robot, 'webhook':robot['webhook']+'&extra=1'})]:
            with self.assertRaises(ValueError):
                save({**data, **invalid})
        view = save(data)
        first = view['robot_id']
        self.assertNotIn('routes', view)
        for key in ('secret', 'webhook', 'token'):
            self.assertNotIn(key, json.dumps(view))
        self.assertNotIn(robot['secret'].encode(), (self.svc.home / ding.FILE).read_bytes())
        self.send.assert_not_called()
        with self.assertRaises(ValueError):
            save(data)
        with self.assertRaises(ValueError):
            test(dict(revision=view['revision'], robot_id=first, confirmed=1))
        self.assertEqual(test(dict(revision=view['revision'], robot_id=first, confirmed=True))['status'], 'accepted')
        with self.assertRaises(ValueError):
            save({**data, 'revision':view['revision']})
        second_robot = {**robot, 'name':'机器人二', 'webhook':robot['webhook'].replace('x'*64,'y'*64)}
        added = save({**data, 'revision':view['revision'], 'new_robot':second_robot})
        self.assertEqual(len(added['robots']), 2)
        self.assertEqual(self.real_current(self.svc.home)['token'], 'y'*64)
        second = added['robot_id']
        self.assertEqual(test(dict(revision=added['revision'], robot_id=first, confirmed=True))['status'], 'accepted')
        self.assertEqual(self.send.call_args.args[0]['token'], 'x'*64)
        third = save({**data, 'revision':added['revision'], 'new_robot':{**robot, 'group':'另一群'}})
        image_view = save(dict(mode='ding', revision=third['revision'], robot_id=first,
                               image_origin='https://images.example.com'))
        with patch.object(ding.dingtalk_images, 'publish', return_value='https://images.example.com/demo') as publish:
            self.assertEqual(test(dict(revision=image_view['revision'], robot_id=first, confirmed=True))['status'], 'accepted')
        self.send.assert_called_with(self.real_current(self.svc.home), image_url='https://images.example.com/demo')
        self.assertTrue(publish.call_args.args[2].startswith(b'\xff\xd8'))
        delete = lambda view, rid: self.svc.dispatch('notification-delete', dict(revision=view['revision'], robot_id=rid, confirmed=True))
        removed = delete(image_view, second)
        self.assertEqual(removed['robot_id'], first)
        self.assertEqual(self.real_current(self.svc.home)['revision'], removed['revision'])
        with self.assertRaises(ValueError):
            delete(image_view, first)
        remaining = delete(removed, first)
        self.assertEqual(remaining['mode'], 'ding')
        self.assertEqual(remaining['robot_id'], third['robot_id'])
        self.assertEqual([r['group'] for r in remaining['robots']], ['另一群'])
        disabled = save(dict(mode='off', revision=remaining['revision']))
        self.assertIsNone(self.real_current(self.svc.home))
        self.assertEqual(disabled['robots'], remaining['robots'])
        self.assertEqual(delete(disabled, third['robot_id'])['robots'], [])

    def test_webhook_groups_and_robots_are_individually_selectable(self):
        self.lookup.side_effect = self.real_current
        with patch.object(ding, 'protect', side_effect=lambda raw, **_: raw):
            def add(revision, group, name, token):
                return self.svc.dispatch('notification-save', dict(mode='ding', revision=revision,
                    new_robot=dict(group=group, name=name,
                        webhook='https://oapi.dingtalk.com/robot/send?access_token='+token*64,
                        secret='SEC'+'s'*64)))
            one=add('', 'North', 'A', 'a')
            two=add(one['revision'], 'North', 'B', 'b')
            three=add(two['revision'], 'South', 'C', 'c')
            view=self.svc.dispatch('notification-settings', {})
            self.assertEqual(len(view['robots']), 3)
            for rid, token in ((one['robot_id'], 'a'*64), (two['robot_id'], 'b'*64),
                               (three['robot_id'], 'c'*64)):
                with patch.object(ding, 'send', return_value='accepted') as send:
                    result=self.svc.dispatch('notification-test', dict(revision=view['revision'],
                        robot_id=rid, confirmed=True))
                    self.assertEqual(result['status'], 'accepted')
                    self.assertEqual(send.call_args.args[0]['token'], token)
            self.image()
            self.act('ack')
            record = self.svc.records()[0]
            self.assertEqual({(t['group'], t['name']) for t in record['notify_targets']},
                             {('North', 'A'), ('North', 'B'), ('South', 'C')})
            for sid in ('a'*64, 'b'*64, 'c'*64, 'SEC'+'s'*64):
                self.assertNotIn(sid, json.dumps(record))
            with patch.object(ding, 'send', return_value='accepted') as send:
                with self.assertRaises(ValueError):
                    self.act('notify', group='South', revision=view['revision'], notify_target=two['robot_id'])
                send.assert_not_called()
                self.assertEqual(self.act('notify', group='North', revision=view['revision'],
                                          notify_target=two['robot_id']), 'accepted')
                send.assert_called_once()
                self.assertEqual(send.call_args.args[0]['token'], 'b'*64)
            self.assertEqual(self.svc.records()[0]['actions']['recipient']['note'], 'North / B')
            self.send.assert_not_called()

    def test_preserve_legacy_robot_without_bindings(self):
        ding._save(self.svc.home, self.config)
        view = self.svc.dispatch('notification-settings', {})
        self.assertEqual(view['robots'], [dict(id='legacy', group='team1', name='原有机器人', mode='ding')])
        self.assertNotIn('routes', view)
        self.assertNotIn('bindings', self.real_current(self.svc.home))
        self.assertEqual(self.real_current(self.svc.home)['revision'], self.config['revision'])

    def test_file_timing_uses_final_analysis_event_not_run_duration(self):
        from utils.result_store import ResultStore
        out = self.img.parents[1]
        (out.parent/'config.yaml').write_text('{}', encoding='utf8')
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(dict(url='a.mp4')),))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')", (self.run_id,))
            db.execute("UPDATE runs SET status='completed',ended=999 WHERE id=?", (self.run_id,))
        self.assertIsNone(self.svc._status()['file_runs'][0]['analysis_elapsed_s'])
        for kind, elapsed in [('camera_done', 15.125), ('spectrum_done', 62.75)]:
            store = ResultStore(out, self.run_id)
            try:
                store.add(dict(kind='camera_inference_done'))
                store.add(dict(kind=kind, analysis_elapsed_s=elapsed))
                store.add(dict(kind='camera_done', analysis_elapsed_s=None))
            finally:
                store.close()
            status = self.svc._status()
            for key in ['file_runs','runs']:
                self.assertEqual(status[key][0]['analysis_elapsed_s'], elapsed)
            self.assertEqual(status['runs'][0]['counts'], {'measurement':1, 'alarm':1})
        with connection(self.svc.db) as db:
            db.execute("UPDATE runs SET status='stopped' WHERE id=?", (self.run_id,))
        self.assertIsNone(self.svc._status()['runs'][0]['analysis_elapsed_s'])

    def test_retry_without_measurements_keeps_count_alarm_visible(self):
        new = 'd'*32
        payload = dict(pid='全画面', ts=0, t0=None, t1=None, image=None,
                       hits=[dict(metric='target_count', detail='未检测到目标', value=0, limit=None)])
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(dict(url='a.mp4')),))
            db.execute("UPDATE runs SET status='completed',ended=2 WHERE id=?", (self.run_id,))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')", (self.run_id,))
            db.execute("INSERT INTO runs(id,route,version,task,status,started,ended) VALUES(?,'fixture',1,'pole','failed',3,4)", (new,))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'alarm',0,?)", (new,json.dumps(payload)))
        self.assertEqual(self.svc.latest()['fixture']['id'], self.run_id)
        alarm, = [a for a in self.svc.records() if a['data']['run']==new]
        self.assertEqual(alarm['type'], 'pole_count')
        self.assertIn('未检测到目标', alarm['detail'])

    def test_file_retry_replaces_results_and_alarms_only_on_success(self):
        new = 'b'*32
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(dict(url='a.mp4')),))
            db.execute("UPDATE runs SET status='completed',ended=2 WHERE id=?", (self.run_id,))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')", (self.run_id,))
            db.execute("INSERT INTO routes VALUES('fixture',2,?,2)", (json.dumps(dict(url='a.mp4',name='renamed')),))
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES(?,'fixture',2,'pole','running',3)", (new,))
            db.execute("INSERT INTO results(run,kind,ts,payload) SELECT ?,'alarm',1,payload FROM results WHERE id=1", (new,))
        def verify(expected):
            status = self.svc._status()
            self.assertEqual([r['id'] for r in status['runs']], [expected])
            self.assertEqual([r['data']['run'] for r in self.svc.records()], [expected])
            self.assertEqual(self.svc.latest()['fixture']['id'], expected)
            self.assertEqual(self.svc.overview.read(recent=True)['runs'][0]['run'], expected)
            return status['file_runs'][0]
        self.assertFalse(verify(new)['usable'])
        for state in ['failed','stopped','completed']:
            with connection(self.svc.db) as db:
                db.execute('UPDATE runs SET status=?,ended=4 WHERE id=?', (state,new))
            self.assertEqual(verify(self.run_id)['retry_status'], state)
        with connection(self.svc.db) as db:
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')", (new,))
        self.assertTrue(verify(new)['usable'])
        with self.assertRaisesRegex(ValueError, '未找到对应告警'):
            self.act('ack')
        self.svc.clear_run(new, True)
        self.assertEqual(self.svc.records(), [])
        self.assertEqual(self.svc.latest(), {})
        self.assertEqual(self.svc._status()['runs'], [])

    def test_file_task_scope_and_completion_beyond_history_limit(self):
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(dict(url='a.mp4')),))
            db.execute("UPDATE runs SET status='completed',ended=2 WHERE id=?", (self.run_id,))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')", (self.run_id,))
            db.execute("INSERT INTO routes VALUES('fixture',2,?,2)", (json.dumps(dict(url='b.mp4')),))
        self.assertFalse(self.svc._status()['file_runs'])
        with connection(self.svc.db) as db:
            db.execute("INSERT INTO runs(id,route,version,task,status,started,ended) VALUES('other','fixture',2,'pole','completed',3,4)")
            db.execute("INSERT INTO routes VALUES('fixture',3,?,3)", (json.dumps(dict(url='a.mp4')),))
            db.execute("INSERT INTO routes VALUES('live',1,?,1)", (json.dumps(dict(url='rtsp://example/cam')),))
        self.assertEqual({r['id'] for r in self.svc._status()['runs']}, {self.run_id,'other'})
        with connection(self.svc.db) as db:
            for i in range(20):
                db.execute("INSERT INTO runs(id,route,version,task,status,started,ended) VALUES(?,'live',1,'pole','completed',?,?)", (str(i),i+5,i+6))
        status = self.svc._status()
        self.assertEqual(len(status['runs']), 20)
        self.assertTrue(all(r['route']=='live' for r in status['runs']))
        self.assertEqual([r['id'] for r in status['file_runs'] if r['usable']], [self.run_id])

    def test_clear_only_completed_run_and_preserve_baseline(self):
        from utils.upload_queue import enqueue
        self.image()
        self.act('ack')
        clear = lambda **kw: self.svc.dispatch('clear-run', dict(id=self.run_id, confirmed=True) | kw)
        with self.assertRaises(ValueError):
            clear()
        with self.assertRaises(ValueError):
            clear(id='../other')
        other = 'c'*32
        with connection(self.svc.db) as db:
            db.execute("UPDATE runs SET status='completed',ended=2,baseline='baseline' WHERE id=?", (self.run_id,))
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES(?,'fixture',1,'pole','running',3)", (other,))
            db.execute("INSERT INTO assets VALUES('baseline','init_frame.jpg',?,'checksum')", (b'baseline',))
            db.execute("INSERT INTO results VALUES(2,?,'measurement',1,'{}')", (self.run_id,))
            db.execute("INSERT INTO results VALUES(3,?,'measurement',3,'{}')", (other,))
            db.execute("INSERT INTO current_snapshots VALUES(?,'{}')", (self.run_id,))
            db.execute("INSERT INTO managed_alarm_jobs(result_id,run,kind,camera,subject,seq,alarm_id) VALUES(2,?,'measurement','fixture','P1',1,1)", (self.run_id,))
        folder = self.svc.home / self.run_id
        enqueue(folder, 'finish', ['completed', 2])
        with self.assertRaisesRegex(ValueError, '待补传'):
            clear()
        from contextlib import closing
        from utils.upload_queue import open_queue
        with closing(open_queue(folder)) as queue, queue:
            queue.execute('DELETE FROM queue')
        with self.assertRaises(ValueError):
            clear(confirmed=False)
        with patch('route_service.shutil.rmtree', side_effect=PermissionError):
            self.assertEqual(clear(), {'files_pending': True})
        self.assertEqual(self.svc.records(), [])
        self.assertTrue(any(r['files_pending'] for r in self.svc.status()['runs']))
        with self.assertRaises(ValueError):
            self.svc.image(self.run_id, self.img.name)
        self.assertEqual(clear(), {'files_pending': False})
        self.assertFalse(folder.exists())
        self.assertEqual([r['id'] for r in self.svc.status()['runs']], [other])
        with connection(self.svc.db) as db:
            self.assertEqual([r[0] for r in db.execute('SELECT id FROM results')], [3])
            self.assertEqual(db.execute('SELECT content FROM assets').fetchone()[0], b'baseline')
            self.assertEqual(db.execute('SELECT baseline FROM runs WHERE id=?', (self.run_id,)).fetchone()[0], 'baseline')

    def test_clear_all_includes_history_beyond_recent_list(self):
        from contextlib import closing
        from utils.upload_queue import enqueue, open_queue

        clear = lambda confirmed=True: self.svc.dispatch('clear-all-runs', {'confirmed': confirmed})
        ids = [f'{i:032x}' for i in range(1, 22)]
        with connection(self.svc.db) as db:
            for i, rid in enumerate(ids, 2):
                db.execute("INSERT INTO runs(id,route,version,task,status,started,ended) VALUES(?,'fixture',1,'pole','completed',?,?)", (rid, i, i + 1))
                db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')", (rid,))
        with self.assertRaisesRegex(ValueError, '停止分析'):
            clear()
        with connection(self.svc.db) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM results').fetchone()[0], 22)
            db.execute("UPDATE runs SET status='completed',ended=2 WHERE id=?", (self.run_id,))
        self.assertNotIn(self.run_id, [r['id'] for r in self.svc.status()['runs']])
        folder = self.svc.home / self.run_id
        enqueue(folder, 'finish', ['completed', 2])
        with self.assertRaisesRegex(ValueError, '待补传'):
            clear()
        with connection(self.svc.db) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM results').fetchone()[0], 22)
        with closing(open_queue(folder)) as queue, queue:
            queue.execute('DELETE FROM queue')
        with self.assertRaises(ValueError):
            clear(False)
        self.assertEqual(clear(), {'cleared': 22, 'files_pending': 0})
        self.assertEqual(clear(), {'cleared': 0, 'files_pending': 0})
        self.assertFalse(folder.exists())
        self.assertEqual(self.svc.status()['runs'], [])
        with connection(self.svc.db) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM results').fetchone()[0], 0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM runs').fetchone()[0], 22)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM routes WHERE id='fixture'").fetchone()[0], 1)

    def test_stale_selection_cannot_send_to_different_robot_in_same_group(self):
        self.image()
        self.act('ack')
        switched = dict(self.config, token='y'*64, name='备用机器人', revision='c'*32)
        self.lookup.return_value = switched
        record = self.svc.records()[0]
        self.assertEqual(record['notify_robot'], '备用机器人')
        self.assertEqual(record['notify_revision'], switched['revision'])
        with self.assertRaisesRegex(ValueError, '通知渠道已变更'):
            self.act('notify')
        self.send.assert_not_called()
        self.assertEqual(self.act('notify', revision=switched['revision']), 'accepted')
        self.assert_sent(switched, replay=False)


class DingTransportTests(unittest.TestCase):
    def test_examples_do_not_show_internal_ids(self):
        for sample in alarm_message.examples():
            for variant in ('text', 'image'):
                self.assertNotRegex(sample[variant], r'告警编号|按编号|run-\d+')
                self.assertIn('监测位置', sample[variant])
                self.assertIn('报警证据', sample[variant])

    def test_threshold_boundaries_and_single_metric_names(self):
        for ratio, level in [(1,1),(1.49,1),(1.5,2),(1.99,2),(2,3)]:
            for metric, label in [('amplitude_mm','支架振幅超限'),('deflection_mm','支架挠度超限')]:
                info = dict(pid='M2',ts=3723.25,hits=[dict(metric=metric,value=-ratio,limit=1)])
                notice = alarm_message.build('marker','video',{},info,None,replay=True)
                self.assertEqual(notice.level, level)
                self.assertEqual(notice.alarm_type, label)
                self.assertIn('01:02:03.25', notice.text(False))
                if ratio == 1:
                    self.assertIn('达到阈值', notice.text(False))

    def test_decimal_severity_boundary(self):
        event = dict(pid='P2', hits=[dict(metric='delta_total_deg',value=-0.3,limit=0.2)])
        self.assertEqual(alarm_message.build('pole','cam',{},event,None,replay=False).level, 2)

    def test_user_label_cannot_embed_extra_picture_or_mention(self):
        info = dict(pid='P1',ts=3,hits=[dict(metric='delta_fb_deg',value=1,limit=1)])
        cfg = dict(name='a\n@所有人 ![x](https://other.example/bad)', view='**机位**')
        notice = alarm_message.build('pole','cam',cfg,info,None,replay=False)
        text = notice.message('https://images.example.com/demo')['markdown']['text']
        self.assertEqual(text.count('!['), 1)
        self.assertNotIn('other.example', text)
        self.assertNotIn('@所有人', text)
        self.assertNotIn('**机位**', text)

    def test_signed_request(self):
        import base64
        import hmac
        from urllib.parse import parse_qs, urlsplit
        config = dict(token='x'*64, secret='SEC'+'s'*64)
        info = dict(pid='P1',ts=1,hits=[dict(metric='delta_lr_deg', value=4, limit=3)])
        notice = alarm_message.build('pole','cam',{},info,None,replay=False)
        replay = alarm_message.build('pole','video',{},info,None,replay=True)
        with patch.object(ding.http.client, 'HTTPSConnection') as https:
            client = https.return_value
            response = client.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"errcode":0}'
            self.assertEqual(ding.send(config, notice), 'accepted')
            https.assert_called_once_with(ding.HOST, timeout=8)
            method, path, raw = client.request.call_args.args
            self.assertEqual(method, 'POST')
            params = parse_qs(urlsplit(path).query)
            secret = config['secret']
            self.assertEqual(base64.b64decode(params['sign'][0]),
                hmac.digest(secret.encode(), (params['timestamp'][0]+chr(10)+secret).encode(), 'sha256'))
            self.assertIn('立柱倾角变化超限', json.loads(raw)['text']['content'])
            self.assertNotRegex(raw.decode(), r'告警编号|按编号|run-\d+')
            url = 'https://images.example.com/ding-evidence/demo.jpg'
            for payload, label in [(notice, '现场证据图'), (None, '测试示意图')]:
                self.assertEqual(ding.send(config, payload, image_url=url), 'accepted')
                message = json.loads(client.request.call_args.args[2])
                self.assertEqual(message['msgtype'], 'markdown')
                self.assertNotRegex(json.dumps(message, ensure_ascii=False), r'告警编号|按编号|run-\d+')
                self.assertIn(f'![{label}]({url})', message['markdown']['text'])
                self.assertIn('约 30 分钟', message['markdown']['text'])
            for image_url, kind, field in [(None, 'text', 'content'), (url, 'markdown', 'text')]:
                self.assertEqual(ding.send(config, replay, image_url=image_url), 'accepted')
                content = json.loads(client.request.call_args.args[2])[kind][field]
                self.assertIn('视频回放 · 非实时', content)
                self.assertNotRegex(content, r'告警编号|按编号|run-\d+')
                if image_url:
                    self.assertIn(f'![回放证据图]({image_url})', content)
            for body, status in [(b'{"errcode":310000}', 'rejected'), (b'{"errcode":false}', 'unknown')]:
                response.read.return_value = body
                self.assertEqual(ding.send(config), status)
