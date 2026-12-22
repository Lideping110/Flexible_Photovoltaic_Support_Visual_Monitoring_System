import io
import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import Mock, patch

import media_gateway as media
from camera_manager import CameraManager, CameraMailbox, ExternalCameraManager, address, protect
from utils.persist import atomic_write_json


class CameraTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = tmp.name
        self.main = 'rtsp://user:example@192.168.1.64:554/live/101'
        self.sub = self.main[:-1] + '2'

    def test_address_policy(self):
        self.assertEqual(address(self.main), self.main)
        for bad in ('http://192.168.1.1/live', 'rtsp://127.0.0.1/x', 'rtsp://localhost',
                    'rtsp://192.168.1.2:99999/live', 'rtsp://192.168.1.3/live\n', None):
            with self.assertRaises(ValueError):
                address(bad)

        with self.assertRaisesRegex(ValueError, '反斜杠'):
            address(r'rtsp\://192.168.1.2/live')

    def test_only_safe_upstream_reasons_reach_inventory(self):
        manager = CameraManager(self.home)
        manager.devices = {'cam64': {'main': self.main}}
        prefix = b'2026/12/21 10:00:00 ERR [path cam64] [RTSP source] '
        for detail, hint in [(b'bad status code: 400 (Bad Request)', '400'),
                             (b'bad status code: 401 (Unauthorized)', '401'),
                             (b'bad status code: 403 (Forbidden)', '403'),
                             (b'bad status code: 404 (Not Found)', '404'),
                             (b'bad status code: 461 (Unsupported Transport)', '461'),
                             (b'read tcp: i/o timeout', '超时'), (b'EOF', '中断'), (b'unknown', '拉取')]:
            line = prefix + detail + b' ' + self.main.encode() + b'\n'
            media._collect_source_errors(io.BytesIO(line), manager.devices, manager.problems)
            view = manager.snapshot()
            self.assertIn(hint, view['devices'][0]['reason'])
            self.assertNotIn('example', str(view))
            self.assertNotIn('192.168', str(view))
        manager.online['cam64'] = True
        self.assertNotIn('reason', manager.snapshot()['devices'][0])
        unrelated = prefix.replace(b'cam64', b'zzsubcam64') + b'bad status code: 401\n'
        unrelated += prefix.replace(b'RTSP source', b'RTSP reader') + b'bad status code: 404\n'
        problems = {}
        media._collect_source_errors(io.BytesIO(unrelated), manager.devices, problems)
        self.assertEqual(problems, {})

    def test_substream_on_demand(self):
        cfg = media.configuration(['a', 'b'], ['a'])['paths']
        state = dict(cameras=['a', 'b'], subs=['a'], key='fixture')
        with patch.object(media, 'registry', return_value=state):
            source = media.preview('a', sub=True)['path']
            self.assertTrue(cfg[source]['sourceOnDemand'])
            grant = media.preview('a', sub=True, compatible=True)
            self.assertIn(media.RTSP + source + ' ', cfg[grant['path']]['runOnDemand'])
            self.assertTrue(media.authorized(dict(action='read', protocol='hls', path=grant['path'],
                                                  query='ticket=' + grant['ticket']), state))
            with self.assertRaises(ValueError):
                media.preview('b', sub=True)

    @unittest.skipUnless(os.name == 'nt', 'Windows DPAPI')
    def test_registration_restart_and_rollback(self):
        @contextmanager
        def running(devices, problems=None):
            if 'bad' in devices:
                raise RuntimeError('startup failed')
            yield Mock(**{'poll.return_value': None})

        with patch.object(media, 'running', running):
            m = CameraManager(self.home)
            m.start()
            try:
                add = dict(action='add', id='cam64', main=self.main, sub=self.sub, revision=m.revision)
                view = m.change(add)
                self.assertNotIn(self.main, str(view))
                self.assertNotIn(self.main.encode(), m.file.read_bytes())
                with self.assertRaisesRegex(ValueError, '刷新'):
                    m.change(add)
                before = m.file.read_bytes()
                with self.assertRaisesRegex(ValueError, '保存失败'):
                    m.change(dict(add, id='bad', revision=m.revision))
                self.assertEqual(before, m.file.read_bytes())
                self.assertIsNotNone(m.proc)
                m.change(dict(action='edit', id='cam64', removeSub=True, revision=m.revision))
            finally:
                m.close()
            m = CameraManager(self.home)
            m.start()
            try:
                self.assertEqual(m.devices, {'cam64': dict(main=self.main, sub='')})
                m.change(dict(action='delete', id='cam64', revision=m.revision))
                self.assertFalse(m.devices)
                self.assertIsNone(m.proc)
            finally:
                m.close()

    @unittest.skipUnless(os.name == 'nt', 'Windows DPAPI')
    def test_gateway_mailbox(self):
        manager = CameraManager(self.home)
        proxy = ExternalCameraManager(self.home)
        mailbox = proxy.mailbox
        heartbeat = Path(self.home) / 'gateway-service.json'
        self.assertTrue(proxy.snapshot()['read_only'])

        def call(pool, **data):
            atomic_write_json(heartbeat, dict(manager.snapshot(), ts=time.time()))
            data.update(id=data.get('id', 'cam64'), revision=data.get('revision', manager.revision))
            future = pool.submit(proxy.change, data)
            deadline = time.monotonic() + 5
            while not mailbox.pending.exists() and not future.done() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(mailbox.busy())
            self.assertNotIn(self.main.encode(), mailbox.pending.read_bytes())
            mailbox.consume(manager)
            self.assertFalse(mailbox.busy())
            return future.result(timeout=5)

        @contextmanager
        def running(devices, problems=None):
            if 'bad' in devices:
                raise RuntimeError('startup failed')
            yield Mock()

        self.addCleanup(manager.close)
        with patch.object(media, 'running', running), ThreadPoolExecutor() as pool:
            view = call(pool, action='add', main=self.main)
            self.assertEqual(view['devices'][0]['id'], 'cam64')
            self.assertFalse(view['read_only'])
            self.assertNotIn(self.main, mailbox.reply.read_text(encoding='utf8'))
            old = manager.revision
            with self.assertRaisesRegex(ValueError, '保存失败'):
                call(pool, action='add', id='bad', main=self.main)
            self.assertEqual(old, manager.revision)
            self.assertEqual(manager.devices['cam64']['main'], self.main)
            with self.assertRaisesRegex(ValueError, '刷新'):
                call(pool, action='edit', revision='old', sub=self.sub)
            self.assertTrue(call(pool, action='edit', sub=self.sub)['devices'][0]['sub'])
            self.assertFalse(call(pool, action='delete')['devices'])

    @unittest.skipUnless(os.name == 'nt', 'Windows DPAPI')
    def test_invalid_or_expired_requests_are_discarded(self):
        mailbox = CameraMailbox(Path(self.home))
        manager = Mock()
        for payload in (b'plaintext', protect(json.dumps(dict(id='test', expires=time.monotonic()-1, data={})).encode())):
            mailbox.pending.write_bytes(payload)
            mailbox.consume(manager)
            self.assertFalse(mailbox.busy())
            self.assertFalse(mailbox.reply.exists())
        manager.change.assert_not_called()

    def test_unreadable_file_is_preserved(self):
        m = CameraManager(self.home)
        m.file.write_bytes(b'invalid')
        m.start()
        with self.assertRaisesRegex(ValueError, '不可修改'):
            m.change({})
        self.assertEqual(m.file.read_bytes(), b'invalid')
        m.close()
