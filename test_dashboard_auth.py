"""Local WSGI auth regression; never touches production credentials."""
import io
import json
import tempfile
import unittest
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

    def request(self, path, data=None, ip="127.0.0.1", origin="http://localhost", web=None, cookie=""):
        raw = json.dumps(data).encode() if data is not None else b""
        env = {"PATH_INFO": path, "REQUEST_METHOD": "POST" if data is not None else "GET",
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

    def test_local_camera_management(self):
        from unittest.mock import Mock
        self.web.app.routes = Mock()
        self.web.app.routes.dispatch.return_value = {'devices': []}
        cookie = self.request('/api/auth/setup', self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        self.assertEqual(self.request('/api/routes/cameras', cookie=cookie)['status'], 200)
        self.assertEqual(self.request('/api/routes/camera-change', {}, cookie=cookie, ip='192.168.1.10')['status'], 403)
        self.assertEqual(self.request('/api/routes/alarm-action', {'action':'notify'}, cookie=cookie, ip='192.168.1.10')['status'], 403)
        self.web.app.routes.dispatch.assert_called_once_with('cameras', {})

    def test_notification_settings_auth(self):
        from unittest.mock import Mock
        self.web.app.routes = Mock()
        self.web.app.routes.dispatch.return_value = {}
        cookie = self.request('/api/auth/setup', self.setup_data())['headers']['Set-Cookie'].split(';')[0]
        for action, data in [('notification-settings', None), ('notification-save', {}), ('notification-test', {})]:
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
