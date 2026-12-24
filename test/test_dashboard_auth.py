"""Local WSGI auth regression; never touches production credentials."""
import io
import json
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dashboard_web import DashboardWeb


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "state" / "auth.json"
        self.password = "test-only-Password-2026"
        self.web = self.new_web()

    def tearDown(self):
        self.tmp.cleanup()

    def new_web(self, **kwargs):
        return DashboardWeb(lambda e, s: [], {}, auth_path=self.path, password="", **kwargs)

    def request(self, path, data=None, ip="127.0.0.1", origin="http://localhost", web=None, cookie="", query=""):
        raw = json.dumps(data).encode() if data is not None else b""
        env = {"PATH_INFO": path, "QUERY_STRING": query, "REQUEST_METHOD": "POST" if data is not None else "GET",
               "CONTENT_TYPE": "application/json", "CONTENT_LENGTH": str(len(raw)),
               "wsgi.input": io.BytesIO(raw), "wsgi.url_scheme": "http",
               "HTTP_HOST": "localhost", "HTTP_ORIGIN": origin, "REMOTE_ADDR": ip,
               "HTTP_COOKIE": cookie}
        result = {}
        def start(status, headers):
            result.update(status=int(status.split()[0]), headers=dict(headers))
        result["body"] = json.loads(b"".join((web or self.web)(env, start)))
        return result

    def setup_data(self, **kwargs):
        return {"username": "admin", "password": self.password,
                "confirm_password": self.password, **kwargs}

    def test_persistence_session_and_no_overwrite(self):
        status = self.request("/api/auth/status")["body"]
        self.assertEqual(status, {"configured": False, "setup_allowed": True})
        r = self.request("/api/auth/setup", self.setup_data())
        self.assertEqual(r["status"], 201)
        self.assertNotIn(self.password, self.path.read_text())
        cookie = r["headers"]["Set-Cookie"].split(";")[0]
        self.assertEqual(self.request("/api/auth/session", cookie=cookie)["status"], 200)
        before = self.path.read_bytes()
        self.assertEqual(self.request("/api/auth/setup", self.setup_data())["status"], 409)
        self.assertEqual(before, self.path.read_bytes())
        restarted = self.new_web()
        self.assertEqual(self.request("/api/auth/session", web=restarted, cookie=cookie)["status"], 401)
        self.assertTrue(self.request("/api/auth/status", web=restarted)["body"]["configured"])
        login = {"username": "admin", "password": self.password}
        self.assertEqual(self.request("/api/auth/login", login, web=restarted)["status"], 200)
        login["password"] = "wrong"
        self.assertEqual(self.request("/api/auth/login", login, web=restarted)["status"], 401)

    def test_video_preview_requires_login_same_origin_and_get(self):
        path='/api/source-video/demo/1'
        self.assertEqual(self.request(path)['status'],401)
        cookie=self.request('/api/auth/setup',self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        self.assertEqual(self.request(path,origin='http://other',cookie=cookie)['status'],403)
        self.assertEqual(self.request(path,{},cookie=cookie)['status'],405)

    def test_local_camera_management(self):
        self.web.app.routes = Mock()
        self.web.app.routes.dispatch.return_value = {'devices': []}
        cookie = self.request('/api/auth/setup', self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        self.assertEqual(self.request('/api/routes/cameras', cookie=cookie)['status'], 200)
        self.assertEqual(self.request('/api/routes/camera-change', {}, cookie=cookie, ip='192.168.1.10')['status'], 403)
        self.assertEqual(self.request('/api/routes/alarm-action', {'action':'notify'}, cookie=cookie, ip='192.168.1.10')['status'], 403)
        self.web.app.routes.dispatch.assert_called_once_with('cameras', {})

    def test_route_removal_needs_login_same_origin_and_post(self):
        self.web.app.routes = Mock()
        self.web.app.routes.dispatch.return_value = {'id': 'video1'}
        cookie = self.request('/api/auth/setup', self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        path, data = '/api/routes/archive', dict(id='video1', version=1)
        self.assertEqual(self.request(path, data)['status'], 401)
        self.assertEqual(self.request(path, data, cookie=cookie, origin='http://other.test')['status'], 403)
        self.assertEqual(self.request(path, cookie=cookie)['status'], 405)
        self.assertEqual(self.request(path, data, cookie=cookie)['status'], 200)
        self.web.app.routes.dispatch.assert_called_once_with('archive', data)

    def test_notification_settings_auth(self):
        self.web.app.routes = Mock()
        self.web.app.routes.dispatch.return_value = {}
        cookie = self.request('/api/auth/setup', self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        for action, data in [('notification-settings', None), ('notification-save', {}), ('notification-test', {}), ('notification-delete', {}), ('notification-edit', {}), ('clear-run', {}), ('clear-all-runs', {})]:
            path = '/api/routes/' + action
            self.assertEqual(self.request(path, data)['status'], 401)
            self.assertEqual(self.request(path, data, cookie=cookie, ip='192.168.1.10')['status'], 403)
            self.assertEqual(self.request(path, data, cookie=cookie, origin='http://other.test')['status'], 403)
            self.assertEqual(self.request(path, data, cookie=cookie)['status'], 200)

    def test_setup_boundaries(self):
        for ip in ("192.168.1.2", ""):
            self.assertEqual(self.request("/api/auth/setup", self.setup_data(), ip=ip)["status"], 403)
        self.assertEqual(self.request("/api/auth/setup", self.setup_data(), origin="http://evil.example")["status"], 403)
        for data in ([], None, self.setup_data(password="short", confirm_password="short"),
                     self.setup_data(confirm_password="mismatch"), self.setup_data(username="other")):
            if data is not None:
                self.assertEqual(self.request("/api/auth/setup", data)["status"], 400)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.request("/api/auth/status", ip="192.168.1.2")["body"]["setup_allowed"])
        self.assertEqual(self.request("/api/state")["status"], 401)
        self.assertEqual(self.request("/api/auth/setup")["status"], 405)

    def test_managed_geometry_passes_marker_type_and_isolates_runs(self):
        from shutil import copyfile
        from dashboard_environment import EnvironmentService
        from dashboard_web import ROOT
        self.web.environment = Mock()
        routes = self.web.app.routes = Mock(home=Path(self.tmp.name))
        cookie = self.request('/api/auth/setup', self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        def read(q):
            return self.request('/api/environment/elongation', cookie=cookie, query='cam=test&' + q)
        def job(rid, url):
            folder = routes.home / rid
            folder.mkdir()
            copyfile(ROOT / 'cable_force.yaml', folder / 'cable_force.yaml')
            return dict(id=rid, task='marker', config=dict(url=url,
                        marker=dict(fft=dict(window_s=15), static_amp_limit_mm=20)))
        routes.latest.return_value = {'test': job('history', 'sample.mp4')}
        q = 'pinned=1&run_id=history&temperature_mode=manual&temperature_c=12&t=2'
        response = read(q)
        self.assertEqual(response['body']['mode'], 'replay')
        self.assertEqual(response['body']['temperature_c'], 12)
        routes.latest.assert_called_once_with('history')
        self.assertEqual(read(q)['status'], 200)
        self.assertEqual(self.web.run_environment.cache_info().hits, 1)
        routes.latest.return_value = {'test': job('current', '@configured')}
        with patch.object(EnvironmentService, 'weather', return_value={'available': False}):
            self.assertEqual(read('run_id=current')['body']['mode'], 'live')
        self.assertEqual(read('run_id=history')['status'], 400)
        routes.latest.return_value['test']['task'] = 'pole'
        self.assertEqual(read('run_id=current')['status'], 400)

    def test_replay_requires_same_origin_and_unchanged_run_source(self):
        import dashboard
        from utils.replay import ReplayCache
        root = Path(self.tmp.name)
        src = root / 'sample.mp4'
        src.write_bytes(b'original')
        self.web.app = dashboard.Handler(root, None, None, '', '')
        self.web.app.routes = routes = Mock()
        self.web.replays = ReplayCache(root / 'cache')
        job = dict(id='history', started=src.stat().st_mtime + 1, config={'url': src.name})
        routes.latest.return_value = {'cam': job}
        path = '/api/run-video/history/prepare'
        cookie = self.request('/api/auth/setup', self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        self.assertEqual(self.request(path)['status'], 401)
        self.assertEqual(self.request(path, cookie=cookie, origin='http://other')['status'], 403)
        with patch('dashboard_web.ROOT', root), patch('utils.replay.threading.Thread') as worker:
            for _ in range(2):
                self.assertEqual(self.request(path, cookie=cookie)['status'], 202)
            worker.return_value.start.assert_called_once()
            routes.latest.assert_called_with('history')
            self.web.replays.target(src.resolve()).write_bytes(b'compatible')
            self.assertTrue(self.request(path, cookie=cookie)['body']['ready'])
            info = {}
            data = self.web({'PATH_INFO': '/api/run-video/history/video.mp4', 'HTTP_COOKIE': cookie,
                             'HTTP_RANGE': 'bytes=1-3'}, lambda status, headers: info.update(code=status, **dict(headers)))
            self.assertEqual(b''.join(data), b'omp')
            self.assertEqual(info['code'], '206 Partial Content')
            self.assertEqual(info['Content-Type'], 'video/mp4')
            preview = '/api/source-video/cam/7/'
            routes.preview_file.return_value = src
            self.assertEqual(self.request(preview + 'prepare')['status'], 401)
            self.assertEqual(self.request(preview + 'prepare', cookie=cookie, origin='http://other')['status'], 403)
            self.assertTrue(self.request(preview + 'prepare', cookie=cookie)['body']['ready'])
            routes.preview_file.assert_called_once_with('cam', '7')
            worker.return_value.start.assert_called_once()  # share the history cache
            data = self.web({'PATH_INFO': preview + 'video.mp4', 'HTTP_COOKIE': cookie,
                             'HTTP_RANGE': 'bytes=3-5'}, lambda status, headers: info.update(code=status, **dict(headers)))
            self.assertEqual(b''.join(data), b'pat')
            self.assertEqual(info['code'], '206 Partial Content')
            routes.preview_file.side_effect = ValueError('changed version')
            for action in ('prepare', 'video.mp4'):
                self.assertEqual(self.request(preview + action, cookie=cookie)['status'], 404)
            job['started'] = 0
            self.assertEqual(self.request(path, cookie=cookie)['status'], 404)
            job['config']['url'] = '@configured'
            self.assertEqual(self.request(path, cookie=cookie)['status'], 404)
            routes.latest.return_value = {}
            self.assertEqual(self.request(path, cookie=cookie)['status'], 404)

    def test_concurrent_setup(self):
        other = self.new_web()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda w: self.request("/api/auth/setup", self.setup_data(), web=w)["status"], [self.web, other]))
        self.assertEqual(sorted(results), [201, 409])
        self.new_web()

    def test_corrupt_file_fails_closed(self):
        self.path.parent.mkdir()
        self.path.write_text("{}")
        with self.assertRaises(RuntimeError):
            self.new_web()


if __name__ == "__main__":
    unittest.main()
