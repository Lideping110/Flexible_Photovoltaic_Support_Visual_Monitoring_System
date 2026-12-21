import http.client
import tempfile
from pathlib import Path
from threading import Thread
import time
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import cv2
import numpy as np

from utils import dingtalk_images as images, dingtalk_notify as ding


class DingTalkImageTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = dict(mode='ding', revision='f' * 32, image_origin='https://images.example.com')
        self.current = self.enterContext(patch.object(ding, 'current', return_value=self.config))
        self.server = self.enterContext(images.ImageServer(self.home, port=0))
        self.port = self.server.server_port
        self.enterContext(patch.object(images, 'PORT', self.port))
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.jpeg = images.encode(images.sample())

    def req(self, method, path):
        conn = http.client.HTTPConnection(images.HOST, self.port, timeout=3)
        try:
            conn.request(method, path)
            res = conn.getresponse()
            return res.status, dict(res.getheaders()), res.read()
        finally:
            conn.close()

    def test_only_exact_live_image_path(self):
        url = images.publish(self.home, self.config, self.jpeg)
        path = urlsplit(url).path
        self.assertTrue(url.startswith(self.config['image_origin'] + images.PREFIX))
        status, headers, data = self.req('GET', path)
        self.assertEqual((status, data), (200, self.jpeg))
        self.assertEqual(headers['Content-Type'], 'image/jpeg')
        self.assertIn('no-store', headers['Cache-Control'])
        self.assertEqual(self.req('HEAD', path)[2], b'')
        for invalid in ('/', '/api/routes', path + '?x=1', images.PREFIX + '../dingtalk.dpapi',
                        path.replace('.jpg', '.png'), path.replace('ding-evidence', '%64ing-evidence')):
            self.assertEqual(self.req('GET', invalid)[0], 404)
        self.assertEqual(self.req('POST', path)[0], 501)
        images.revoke(self.home, url)
        self.assertEqual(self.req('GET', path)[0], 404)

    def test_expires_and_settings_revoke(self):
        url = images.publish(self.home, self.config, self.jpeg)
        path = urlsplit(url).path
        self.current.return_value = {**self.config, 'revision': 'a' * 32}
        self.assertEqual(self.req('GET', path)[0], 404)
        self.current.return_value = None
        self.assertEqual(self.req('GET', path)[0], 404)
        self.current.return_value = self.config
        expired = f'{int(time.time()) - 1}-' + 'a' * 48 + '.jpg'
        folder = images.spool(self.home)
        (folder / expired).write_bytes(self.config['revision'].encode() + self.jpeg)
        self.assertEqual(self.req('GET', images.PREFIX + expired)[0], 404)
        self.assertEqual(images.purge(folder, time.time()), 1)
        self.assertFalse((folder / expired).exists())

    def test_failed_preflight_cleans_share(self):
        self.current.return_value = None
        with self.assertRaisesRegex(ValueError, '未就绪'):
            images.publish(self.home, self.config, self.jpeg)
        self.assertEqual(list(images.spool(self.home).iterdir()), [])

    def test_capacity_and_jpeg_limits(self):
        with patch.object(images, 'MAX_SHARES', 1):
            images.publish(self.home, self.config, self.jpeg)
            with self.assertRaisesRegex(ValueError, '容量'):
                images.publish(self.home, self.config, self.jpeg)
        data = images.encode(np.zeros((1600, 800, 3), np.uint8))
        self.assertLessEqual(len(data), images.MAX_BYTES)
        self.assertEqual(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape, (1280, 640, 3))

    def test_origin_validation(self):
        self.assertEqual(images.origin(' HTTPS://Images.Example.com/ '), self.config['image_origin'])
        for value in (False, 'https://127.0.0.1', 'http://img.example.com', 'https://img.example.com:9443',
                      'https://img.example.com/x', 'https://x@img.example.com', 'https://abc.local',
                      'https://img.example.com#x', 'https://img.example.com?x=1', 'https://localhost'):
            with self.assertRaises(ValueError):
                images.origin(value)
