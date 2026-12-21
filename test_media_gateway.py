import unittest
from unittest.mock import patch

import media_gateway as gateway
from dashboard import _cam_live_source


class GatewayTest(unittest.TestCase):
    def test_dashboard_source(self):
        info = {'route1': {'source_type': 'stream', 'source_url': gateway.RTSP + 'cam64'}}
        self.assertEqual(_cam_live_source('route1', info), {'type': 'stream', 'gateway': 'cam64'})
        info['route1']['source_url'] = 'rtsp://example.invalid/live'
        self.assertEqual(_cam_live_source('route1', info)['media'], '/video/route1')

    def test_preview_grants(self):
        state = {'cameras': ['cam64'], 'key': 'test'}
        with patch.object(gateway, 'registry', return_value=state), patch('media_gateway.time.time', return_value=1800000000):
            with self.assertRaises(ValueError):
                gateway.preview('unknown')
            for compatible, protocol in [(False, 'webrtc'), (True, 'hls')]:
                grant = gateway.preview('cam64', compatible)
                req = dict(action='read', protocol=protocol, path=grant['path'], query='ticket='+grant['ticket'])
                self.assertTrue(gateway.authorized(req, state))
                with patch('media_gateway.time.time', return_value=1800000000 + grant['ttl']):
                    self.assertFalse(gateway.authorized(req, state))

    def test_shared_transcode(self):
        paths = gateway.configuration(['cam64'])['paths']
        self.assertFalse(paths['cam64']['sourceOnDemand'])
        self.assertIn('-i ' + gateway.RTSP + 'cam64 ', paths['cam64_avc']['runOnDemand'])
