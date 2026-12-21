import os
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

import media_gateway as media
from camera_manager import CameraManager, address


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
        def running(devices):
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

    def test_unreadable_file_is_preserved(self):
        m = CameraManager(self.home)
        m.file.write_bytes(b'invalid')
        m.start()
        with self.assertRaisesRegex(ValueError, '不可修改'):
            m.change({})
        self.assertEqual(m.file.read_bytes(), b'invalid')
        m.close()
