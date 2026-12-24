"""Local Vue dashboard entry and WSGI session boundary. Monitoring stays in dashboard.py."""
from functools import lru_cache
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import threading
import time
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from utils.replay import ReplayCache

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "frontend" / "dist"
PAGES = {"/", "/index.html", "/login", "/overview", "/pole", "/support", "/settings", "/alarms", "/data", "/analysis", "/records", "/records.html"}
COOKIE = "pv_dashboard_session"
TTL = 8 * 3600


def settings_view(cfg, cameras, force):
    fft = (cfg.get("marker") or {}).get("fft") or {}
    dash = cfg.get("dashboard") or {}
    static = force.get("static_model") or {}
    return {
        "cameras": [{"id": cid, "branch": c.get("branch"), "type": c.get("source_type")}
                    for cid, c in cameras.items()],
        "fft": {k: fft.get(k) for k in ("window_s", "snr", "min_samples", "min_span_s")},
        "stream": {"channel": str(dash.get("stream_channel", "102")), "fps": dash.get("stream_fps", 15)},
        "static": {k: static.get(k) for k in ("model", "bare_horizontal_force_kN", "design_temperature_c", "thermal_expansion_alpha", "E_MPa", "area_mm2", "bare_mass_kg_m", "added_mass_kg_m", "deadband_mm")},
        "spans": [{k: s.get(k) for k in ("id", "low", "high", "L_m")} for s in force.get("paired_spans", [])],
    }


class DashboardWeb:
    def __init__(self, app, settings, offline_path=None, dist=DIST, password=None,
                 auth_path=ROOT / "local_state" / "dashboard_auth.json"):
        self.app, self.settings = app, settings
        self.environment = None
        self.replays = ReplayCache(ROOT / 'local_state' / 'replay_cache')
        # Keep the displacement index across timeupdate requests, isolated by run.
        self.run_environment = lru_cache(maxsize=2)(self._run_environment)
        if hasattr(app, 'output_dir'):
            from dashboard_environment import EnvironmentService
            self.environment = EnvironmentService(ROOT, app.output_dir, app.cam_info,
                window_s=getattr(app, 'marker_window_s', 30.), force_path=getattr(app, 'force_path', None),
                amp_threshold=getattr(app, 'static_amp_limit', 20.))
        self.dist = Path(dist).resolve()
        self.offline_path = Path(offline_path) if offline_path else None
        password = os.environ.get("PV_DASHBOARD_PASSWORD") if password is None else password
        self.salt = secrets.token_bytes(32)
        self.password_hash = self._digest(password) if password else None
        self.auth_path = Path(auth_path)
        self._load_credentials()
        self.sessions = {}
        self.failures = {}
        self.lock = threading.Lock()

    @staticmethod
    def _run_environment(folder, cam, branch, source_type, window_s, threshold):
        from dashboard_environment import EnvironmentService
        info = {cam: {'branch': branch, 'source_type': source_type}}
        return EnvironmentService(ROOT, folder / 'output', info, force_path=folder / 'cable_force.yaml',
                                  window_s=window_s, amp_threshold=threshold)

    def _run_video(self, env, start):
        # Resolve the exact historical version, never the current data source or a client path.
        try:
            _, _, _, rid, action = env['PATH_INFO'].split('/')
            if not rid or action not in ('prepare', 'video.mp4'):
                raise ValueError
            job = next(iter(self.app.routes.latest(rid).values()))
            url = job['config']['url']
            if job['id'] != rid or url == '@configured' or '://' in url:
                raise ValueError
            source = (ROOT / url).resolve()
            if (not source.is_relative_to(ROOT) or not source.is_file()
                    or source.suffix.lower() not in {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
                    or source.stat().st_mtime > job['started']):
                raise ValueError
        except (ValueError, OSError, StopIteration):
            return self._json(start, '404 Not Found', {'error': '原录像已变更、移除或本次运行已清除。'})
        return self._compatible_video(source, action, env, start)

    def _source_video(self, env, start):
        # Revalidate the published version for every poll and every byte-range request.
        try:
            _, _, _, cid, version, action = env['PATH_INFO'].split('/')
            if action not in ('prepare', 'video.mp4'):
                raise ValueError
            source = self.app.routes.preview_file(cid, version).resolve()
            if not source.is_relative_to(ROOT) or not source.is_file():
                raise ValueError
        except (ValueError, OSError):
            return self._json(start, '404 Not Found', {'error': '视频文件或数据源已变更，请刷新列表。'})
        return self._compatible_video(source, action, env, start)

    def _compatible_video(self, source, action, env, start):
        try:
            target = self.replays.target(source)
        except OSError:
            return self._json(start, '404 Not Found', {'error': '原录像不可用。'})
        if action == 'prepare':
            try:
                ready = self.replays.prepare(source, target)
            except (OSError, ValueError) as exc:
                message = str(exc) if isinstance(exc, ValueError) else '无法写入回放缓存，请检查磁盘权限。'
                return self._json(start, '503 Service Unavailable', {'error': message})
            return self._json(start, '200 OK' if ready else '202 Accepted', {'ready': ready})
        return self.app._serve_file(target, 'video/mp4', start, env.get('HTTP_RANGE'))

    def _load_credentials(self):
        try:
            raw = self.auth_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        try:
            doc = json.loads(raw)
            salt = bytes.fromhex(doc["salt"])
            digest = bytes.fromhex(doc["hash"])
            if (doc["version"] != 1 or doc["username"] != "admin"
                    or doc["algorithm"] != "pbkdf2_sha256" or doc["iterations"] != 600_000
                    or len(salt) != 32 or len(digest) != 32):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError("管理员凭据文件损坏，拒绝重新初始化；请由本机管理员检查凭据文件") from None
        self.salt, self.password_hash = salt, digest

    @staticmethod
    def _local(env):
        # 不信任 X-Forwarded-For；部署时不要将初始化接口经本机代理公开。
        try:
            return ipaddress.ip_address(env.get("REMOTE_ADDR", "")).is_loopback
        except ValueError:
            return False

    def _setup(self, env, start):
        if not self._local(env):
            return self._json(start, "403 Forbidden", {"error": "仅允许在服务器本机初始化管理员"})
        try:
            size = int(env.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= 2048 or env.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
                raise ValueError
            data = json.loads(env["wsgi.input"].read(size))
            password = data["password"]
            if (data.get("username") != "admin" or not isinstance(password, str)
                    or not 8 <= len(password) <= 128 or not password.strip()
                    or data.get("confirm_password") != password):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._json(start, "400 Bad Request", {"error": "请使用 admin 账号，输入一致的两次密码（8–128 个字符，不能全为空格）"})
        with self.lock:
            if self.password_hash or self.auth_path.exists():
                return self._json(start, "409 Conflict", {"error": "管理员已设置，请直接登录；不允许重复注册或覆盖密码"})
            salt = secrets.token_bytes(32)
            digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600_000)
            doc = {"version": 1, "username": "admin", "algorithm": "pbkdf2_sha256",
                   "iterations": 600_000, "salt": salt.hex(), "hash": digest.hex()}
            try:
                self.auth_path.parent.mkdir(parents=True, exist_ok=True)
                # O_EXCL 使多进程也不能覆盖已存在的凭据；写入失败则保留现场、拒绝重设。
                fd = os.open(self.auth_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(doc, f)
                    f.flush()
                    os.fsync(f.fileno())
            except FileExistsError:
                return self._json(start, "409 Conflict", {"error": "管理员已设置，请刷新后登录"})
            except OSError:
                return self._json(start, "503 Service Unavailable", {"error": "凭据保存失败，请由本机管理员检查 local_state 目录权限；未创建登录会话"})
            self.salt, self.password_hash = salt, digest
            token = secrets.token_urlsafe(32)
            self.sessions[token] = time.monotonic() + TTL
        return self._json(start, "201 Created", {"user": "admin"}, [self._cookie(token, env)])

    def _digest(self, password):
        return hashlib.pbkdf2_hmac("sha256", password.encode(), self.salt, 600_000)

    @staticmethod
    def _send(start, status, body, ctype, extra=()):
        start(status, [("Content-Type", ctype), ("Content-Length", str(len(body))),
                       ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                       ("X-Frame-Options", "DENY"), *extra])
        return [body]

    def _json(self, start, status, data, extra=()):
        return self._send(start, status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                          "application/json; charset=utf-8", extra)

    @staticmethod
    def _token(env):
        try:
            item = SimpleCookie(env.get("HTTP_COOKIE", "")).get(COOKIE)
            return item.value if item else ""
        except CookieError:
            return ""

    @staticmethod
    def _same_origin(env):
        origin = env.get("HTTP_ORIGIN")
        if origin is None:
            return env.get("HTTP_SEC_FETCH_SITE") not in {"cross-site", "same-site"}
        url = urlsplit(origin)
        return url.scheme in {"http", "https"} and url.netloc.lower() == env.get("HTTP_HOST", "").lower()

    @staticmethod
    def _cookie(token, env):
        secure = "; Secure" if env.get("wsgi.url_scheme") == "https" else ""
        return ("Set-Cookie", f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age={TTL if token else 0}{secure}")

    def _login(self, env, start):
        if not self.password_hash:
            return self._json(start, "503 Service Unavailable", {"error": "后台尚未配置登录密码"})
        try:
            size = int(env.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= 2048 or env.get("CONTENT_TYPE", "").split(";")[0] != "application/json":
                raise ValueError
            data = json.loads(env["wsgi.input"].read(size))
            username, password = data["username"], data["password"]
            if not isinstance(username, str) or not isinstance(password, str) or len(password) > 256:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._json(start, "400 Bad Request", {"error": "登录请求格式不正确"})
        now, ip = time.monotonic(), env.get("REMOTE_ADDR", "local")
        with self.lock:
            if len(self.failures) > 256:
                self.failures = {k: v for k, v in self.failures.items() if v[0] > now}
            until, count = self.failures.get(ip, (0, 0))
            if until <= now:
                until, count = now + 60, 0
            if count >= 8 or (ip not in self.failures and len(self.failures) >= 512):
                return self._json(start, "429 Too Many Requests", {"error": "尝试过多，请稍后再试"})
            self.failures[ip] = (until, count + 1)
        correct = hmac.compare_digest(self._digest(password), self.password_hash)
        if not (username == "admin" and correct):
            return self._json(start, "401 Unauthorized", {"error": "用户名或密码错误"})
        token = secrets.token_urlsafe(32)
        with self.lock:
            self.failures.pop(ip, None)
            self.sessions = {k: v for k, v in self.sessions.items() if v > now}
            self.sessions.pop(self._token(env), None)
            if len(self.sessions) >= 256:
                return self._json(start, "503 Service Unavailable", {"error": "会话数量已达上限"})
            self.sessions[token] = now + TTL
        return self._json(start, "200 OK", {"user": "admin"}, [self._cookie(token, env)])

    def _asset(self, start, rel):
        p = (self.dist / rel).resolve()
        if not p.is_relative_to(self.dist):
            return self._json(start, "404 Not Found", {"error": "不存在"})
        try:
            data = p.read_bytes()
        except OSError:
            return self._json(start, "503 Service Unavailable" if rel == "index.html" else "404 Not Found",
                              {"error": "前端未构建，请在 frontend 执行 npm run build" if rel == "index.html" else "资源不存在"})
        # 不用 mimetypes.guess_type：Windows 注册表缺少 .js 映射时会把脚本下发为
        # text/plain，浏览器在 nosniff 下拒绝执行，整页白屏。
        ctype = {".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8",
                 ".json": "application/json", ".svg": "image/svg+xml", ".webp": "image/webp",
                 ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon",
                 ".woff2": "font/woff2", ".woff": "font/woff"}.get(
                     p.suffix.lower(), "application/octet-stream")
        return self._send(start, "200 OK", data, ctype)

    def _offline(self):
        if not self.offline_path:
            return {"available": False}
        try:
            doc = json.loads(self.offline_path.read_text(encoding="utf-8"))
            if not isinstance(doc.get("cables"), dict):
                return {"available": False}
        except (OSError, ValueError, AttributeError):
            return {"available": False}
        src = (doc.get("inputs") or {}).get("displacement", "")
        return {"available": True, "source": Path(str(src)).parent.name, **{k: doc.get(k) for k in
                ("records", "scenario_only", "shape_model", "shape_verified", "temperature_assumed", "length_input", "baselines", "cables", "window_comparisons")}}

    def __call__(self, env, start):
        path = env["PATH_INFO"]
        method = env.get("REQUEST_METHOD", "GET")
        if path == "/api/auth/status" and method == "GET":
            return self._json(start, "200 OK", {"configured": bool(self.password_hash),
                              "setup_allowed": not self.password_hash and self._local(env)})
        if path in {"/api/auth/login", "/api/auth/logout", "/api/auth/setup"}:
            if method != "POST":
                return self._json(start, "405 Method Not Allowed", {"error": "仅接受 POST"}, [("Allow", "POST")])
            if not self._same_origin(env):
                return self._json(start, "403 Forbidden", {"error": "不接受跨站请求"})
            if path.endswith("/setup"):
                return self._setup(env, start)
            if path.endswith("/login"):
                return self._login(env, start)
            with self.lock:
                self.sessions.pop(self._token(env), None)
            return self._json(start, "200 OK", {"ok": True}, [self._cookie("", env)])
        if path.startswith(('/api/routes/', '/api/route-image/', '/api/baseline-image/')) and hasattr(self.app, 'routes'):
            with self.lock:
                valid = self.sessions.get(self._token(env), 0) > time.monotonic()
            if not valid:
                return self._json(start, '401 Unauthorized', {'error':'请先登录'})
            if not self._same_origin(env):
                return self._json(start, '403 Forbidden', {'error':'不接受跨站请求'})
            action=path.rsplit('/',1)[-1]
            image=path.startswith(('/api/route-image/', '/api/baseline-image/'))
            if action in ('cameras', 'camera-change') and not self._local(env):
                return self._json(start,'403 Forbidden',{'error':'请在服务器本机管理摄像头'})
            if action in ('notification-settings', 'notification-save', 'notification-test', 'notification-delete', 'notification-edit') and not self._local(env):
                return self._json(start, '403 Forbidden', {'error':'请在服务器本机管理钉钉通知'})
            if action in ('clear-run', 'clear-all-runs') and not self._local(env):
                return self._json(start, '403 Forbidden', {'error':'请在服务器本机清除运行数据'})
            if method != ('GET' if image or action in ('list','status','cameras','notification-settings') else 'POST'):
                return self._json(start, '405 Method Not Allowed', {'error':'请求方式不正确'})
            try:
                if image:
                    _,_,_,rid,name=path.split('/')
                    mime = 'image/png' if name.endswith('.png') else 'image/jpeg'
                    reader = self.app.routes.baseline_image if path.startswith('/api/baseline-image/') else self.app.routes.image
                    return self._send(start,'200 OK',reader(rid,name),mime)
                data={}
                if method=='POST':
                    size=int(env.get('CONTENT_LENGTH') or 0)
                    if not 0<size<=128*1024 or env.get('CONTENT_TYPE','').split(';')[0]!='application/json':
                        raise ValueError('需要 JSON 配置，最大 128 KB')
                    data=json.loads(env['wsgi.input'].read(size))
                if action == 'alarm-action' and data.get('action') == 'notify' and not self._local(env):
                    return self._json(start, '403 Forbidden', {'error':'仅允许服务器本机人工发送通知'})
                result=self.app.routes.dispatch(action,data)
                return self._json(start,'202 Accepted' if action=='start' else '200 OK',result)
            except ValueError as exc:
                return self._json(start,'400 Bad Request',{'error':str(exc)[:180]})
            except (TypeError,KeyError,IndexError,AttributeError,OverflowError):
                return self._json(start,'400 Bad Request',{'error':'参数格式不正确，请检查矩阵、数值与必填项'})
            except Exception:
                return self._json(start,'503 Service Unavailable',{'error':'操作失败，请检查视频、标定和本地存储'})
        if path == '/api/environment/location' and method == 'POST':
            with self.lock:
                valid = self.sessions.get(self._token(env), 0) > time.monotonic()
            if not valid:
                return self._json(start, '401 Unauthorized', {'error': '请先登录'})
            if not self._same_origin(env):
                return self._json(start, '403 Forbidden', {'error': '不接受跨站请求'})
            try:
                size = int(env.get('CONTENT_LENGTH') or 0)
                if not 0 < size <= 2048 or env.get('CONTENT_TYPE', '').split(';')[0] != 'application/json':
                    raise ValueError('请求格式错误')
                data = json.loads(env['wsgi.input'].read(size))
                result = self.environment.select(data['id'])
                self.run_environment.cache_clear()
                return self._json(start, '200 OK', result)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                return self._json(start, '400 Bad Request', {'error': str(exc)})
            except OSError:
                return self._json(start, '503 Service Unavailable', {'error': '地区保存失败，请检查本地目录权限'})
        if method != "GET":
            return self._json(start, "405 Method Not Allowed", {"error": "仅接受 GET"}, [("Allow", "GET")])
        if path.startswith("/assets/") or path in {"/brand-logo.webp", "/brand-background.webp"}:
            rel = path.lstrip("/")
            if path.startswith("/assets/") and not (self.dist / rel).resolve().is_relative_to(self.dist / "assets"):
                return self._json(start, "404 Not Found", {"error": "资源不存在"})
            return self._asset(start, rel)
        if path in PAGES:
            return self._asset(start, "index.html")
        with self.lock:
            valid = self.sessions.get(self._token(env), 0) > time.monotonic()
        if not valid:
            return self._json(start, "401 Unauthorized", {"configured": bool(self.password_hash), "error": "请先登录"})
        if path.startswith(('/api/source-video/', '/api/run-video/')) and not self._same_origin(env):
            return self._json(start, '403 Forbidden', {'error':'不接受跨站请求'})
        if path.startswith('/api/source-video/') and path.count('/') == 5 and hasattr(self.app, 'routes'):
            return self._source_video(env, start)
        if path.startswith('/api/run-video/') and hasattr(self.app, 'routes'):
            return self._run_video(env, start)
        if path == "/api/auth/session":
            return self._json(start, "200 OK", {"user": "admin"})
        if path.startswith('/api/environment/') and self.environment:
            q = parse_qs(env.get('QUERY_STRING', ''))
            try:
                if path == '/api/environment/weather':
                    result = self.environment.weather()
                elif path == '/api/environment/districts':
                    result = self.environment.districts(q.get('parent', [''])[0])
                elif path == '/api/environment/elongation':
                    t = float(q['t'][0]) if 't' in q else None
                    manual = float(q['temperature_c'][0]) if 'temperature_c' in q else None
                    cam=q.get('cam',[''])[0]
                    job = None
                    if hasattr(self.app, 'routes'):
                        rid = q.get('run_id', [None])[0]
                        jobs = self.app.routes.latest(rid) if rid and q.get('pinned') == ['1'] else self.app.routes.latest()
                        job = jobs.get(cam)
                        if not job or job['task'] != 'marker' or (rid and rid != job['id']):
                            raise ValueError('运行已切换或清除，请刷新看板')
                    service=self.environment
                    if job and job['task']=='marker':
                        config = job['config']
                        source_type = 'stream' if '://' in config['url'] or config['url'] == '@configured' else 'file'
                        service = self.run_environment(self.app.routes.home / job['id'], cam, job['task'],
                            source_type, config['marker']['fft']['window_s'], config['marker']['static_amp_limit_mm'])
                    result = service.elongation(cam, t,
                        temperature_mode=q.get('temperature_mode', ['historical'])[0],
                        manual_temperature=manual)
                else:
                    raise ValueError('未知环境接口')
                return self._json(start, '200 OK', result)
            except (ValueError, KeyError, TypeError) as exc:
                return self._json(start, '400 Bad Request', {'error': str(exc)})
            except OSError:
                return self._json(start, '503 Service Unavailable', {'error': '运行配置或测量文件暂不可用，请刷新重试'})
        if path == "/api/settings":
            return self._json(start, "200 OK", self.settings)
        if path == "/api/elongation_offline":
            return self._json(start, "200 OK", self._offline())
        return self.app(env, start)
