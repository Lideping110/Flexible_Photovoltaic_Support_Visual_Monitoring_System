import json
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from route_service import RouteService
from utils.managed_db import connection
from utils import dingtalk_notify as ding


class AlarmTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop('PV_POSTGRES_DSN', None)
        self.config = dict(mode='ding', group='team1', token='x'*64, secret='SEC'+'s'*64,
                           revision='b'*32, bindings={'fixture':dict(name='team1', version=1, revision='b'*32)})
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
        data = dict(id='run-1', run=self.run_id, action=action, confirmed=True, group='team1', revision='b'*32)
        return self.svc.dispatch('alarm-action', {**data, **kw})['status']

    def test_order_binding_and_immutable_resolution(self):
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
        for args in [dict(group='other'), dict(confirmed=1)]:
            with self.assertRaises(ValueError):
                self.act('notify', **args)
        with patch.object(ding, 'current', return_value=None):
            with self.assertRaises(ValueError):
                self.act('notify')
        with connection(self.svc.db) as db:
            db.execute("UPDATE routes SET config=? WHERE id='fixture'", (json.dumps(dict(url='video.mp4')),))
        self.assertFalse(self.svc.records()[0]['can_notify'])
        with self.assertRaises(ValueError):
            self.act('notify')
        self.send.assert_not_called()

    def image(self):
        self.img.write_bytes(cv2.imencode('.jpg', np.zeros((8, 8, 3), np.uint8))[1].tobytes())

    def test_notify_once(self):
        self.image()
        self.act('ack')
        for _ in range(2):
            self.assertEqual(self.act('notify'), 'accepted')
        self.send.assert_called_once()
        self.assertEqual(self.svc.records()[0]['actions']['recipient']['note'], 'team1')
        self.send.assert_called_once_with(self.config, 1)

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
        self.send.assert_called_once_with(self.config, 1, image_url='https://images.example.com/image')
        self.assertEqual(self.svc.records()[0]['actions']['channel']['note'], '钉钉群（附图）')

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
        data = dict(mode='ding', revision='', group='值班组', routes={'fixture':1},
                    webhook='https://oapi.dingtalk.com/robot/send?access_token='+'x'*64, secret='SEC'+'s'*64)
        for key, value in [('mode','miao'), ('routes',{'fixture':2}), ('webhook',data['webhook']+'&extra=1')]:
            with self.assertRaises(ValueError):
                save({**data, key:value})
        view = save(data)
        self.assertTrue(view['routes'][0]['bound'])
        for key in ('secret', 'webhook', 'token'):
            self.assertNotIn(key, json.dumps(view))
        self.assertNotIn(data['secret'].encode(), (self.svc.home / ding.FILE).read_bytes())
        self.send.assert_not_called()
        with self.assertRaises(ValueError):
            save(data)
        with self.assertRaises(ValueError):
            test(dict(revision=view['revision'], confirmed=1))
        self.assertEqual(test(dict(revision=view['revision'], confirmed=True))['status'], 'accepted')
        edited = save(dict(mode='ding', revision=view['revision'], group='值班组', routes={}))
        self.assertFalse(edited['routes'][0]['bound'])
        with self.assertRaises(ValueError):
            test(dict(revision=view['revision'], confirmed=True))
        image_view = save(dict(mode='ding', revision=edited['revision'], group='值班组', routes={},
                               image_origin='https://images.example.com'))
        with patch.object(ding.dingtalk_images, 'publish', return_value='https://images.example.com/demo') as publish:
            self.assertEqual(test(dict(revision=image_view['revision'], confirmed=True))['status'], 'accepted')
        self.send.assert_called_with(ding.load(self.svc.home), image_url='https://images.example.com/demo')
        self.assertTrue(publish.call_args.args[2].startswith(b'\xff\xd8'))
        off = save(dict(mode='off', revision=image_view['revision']))
        self.assertEqual(off['image_origin'], '')
        self.assertEqual(off['mode'], 'off')
        self.assertNotIn('secret', ding.load(self.svc.home))

    def test_old_route_blocks_send(self):
        self.image()
        self.act('ack')
        with connection(self.svc.db) as db:
            db.execute("INSERT INTO routes VALUES('fixture',2,?,2)", (json.dumps(dict(url='@configured')),))
        self.assertFalse(self.svc.records()[0]['can_notify'])
        with self.assertRaises(ValueError):
            self.act('notify')
        self.send.assert_not_called()


class DingTransportTests(unittest.TestCase):
    def test_signed_request(self):
        import base64
        import hmac
        from urllib.parse import parse_qs, urlsplit
        config = dict(token='x'*64, secret='SEC'+'s'*64)
        with patch.object(ding.http.client, 'HTTPSConnection') as https:
            client = https.return_value
            response = client.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"errcode":0}'
            self.assertEqual(ding.send(config, 2), 'accepted')
            https.assert_called_once_with(ding.HOST, timeout=8)
            method, path, raw = client.request.call_args.args
            self.assertEqual(method, 'POST')
            params = parse_qs(urlsplit(path).query)
            secret = config['secret']
            self.assertEqual(base64.b64decode(params['sign'][0]),
                hmac.digest(secret.encode(), (params['timestamp'][0]+chr(10)+secret).encode(), 'sha256'))
            self.assertIn('run-2', json.loads(raw)['text']['content'])
            url = 'https://images.example.com/ding-evidence/demo.jpg'
            for pk, label in [(2, '现场证据图'), (None, '测试示意图')]:
                self.assertEqual(ding.send(config, pk, image_url=url), 'accepted')
                message = json.loads(client.request.call_args.args[2])
                self.assertEqual(message['msgtype'], 'markdown')
                self.assertIn(f'![{label}]({url})', message['markdown']['text'])
                self.assertIn('约 30 分钟', message['markdown']['text'])
            for body, status in [(b'{"errcode":310000}', 'rejected'), (b'{"errcode":false}', 'unknown')]:
                response.read.return_value = body
                self.assertEqual(ding.send(config), status)
