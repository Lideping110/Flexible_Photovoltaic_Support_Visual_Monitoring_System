"""Short-lived, opt-in JPEG shares for DingTalk; not a dashboard proxy."""
import argparse
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
import secrets
from threading import Lock
import time

HOST = '127.0.0.1'
PORT = 8024
PREFIX = '/ding-evidence/'
TTL = 30 * 60
MAX_BYTES = 512 * 1024
MAX_SHARES = 256
NAME = re.compile(r'([0-9]{10})-[a-f0-9]{48}[.]jpg')
REVISION = re.compile(r'[a-f0-9]{32}')
_domain = re.compile(r'https://(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?[.])+[a-z]{2,63}')
_lock = Lock()


def origin(value):
    if not isinstance(value, str):
        raise ValueError('请填写专用图片 HTTPS 域名')
    value = value.strip().lower().removesuffix('/')
    if not _domain.fullmatch(value) or value.endswith(('.local', '.localhost', '.test', '.internal', '.invalid')):
        raise ValueError('请填写专用图片 HTTPS 域名，不含 IP、端口、路径或参数')
    return value


def spool(home):
    return home / 'dingtalk_evidence_shares'


def purge(folder, now):
    count = 0
    for path in folder.iterdir():
        match = NAME.fullmatch(path.name)
        if match and int(match[1]) <= now:
            path.unlink(missing_ok=True)
        elif match:
            count += 1
        elif re.fullmatch(r'[a-f0-9]{48}[.]tmp', path.name):
            try:
                if path.stat().st_mtime < now - TTL:
                    path.unlink(missing_ok=True)
            except FileNotFoundError:
                pass
    return count


def encode(frame):
    import cv2
    h, w = frame.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    for quality in (80, 60, 40):
        ok, data = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and data.nbytes <= MAX_BYTES:
            return data.tobytes()
    raise ValueError('告警附图无法压缩到允许的大小，未发送')


def sample():
    import cv2
    import numpy as np
    frame = np.full((384, 768, 3), (34, 28, 18), dtype=np.uint8)
    cv2.rectangle(frame, (30, 30), (738, 354), (210, 155, 75), 2)
    cv2.putText(frame, 'DINGTALK IMAGE TEST', (64, 168), cv2.FONT_HERSHEY_SIMPLEX, 1.45, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, 'DEMO ONLY - NO SITE DATA', (64, 239), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (220, 195, 145), 2, cv2.LINE_AA)
    return frame


def publish(home, config, jpeg):
    revision = config['revision']
    base = origin(config['image_origin'])
    if not REVISION.fullmatch(revision) or not jpeg or len(jpeg) > MAX_BYTES:
        raise ValueError('告警附图发布参数无效，未发送')
    folder = spool(home)
    ident = secrets.token_hex(24)
    name = f'{int(time.time()) + TTL}-{ident}.jpg'
    path, tmp = folder / name, folder / (ident + '.tmp')
    with _lock:
        try:
            folder.mkdir(exist_ok=True)
            if purge(folder, time.time()) >= MAX_SHARES:
                raise ValueError('短时图片服务容量已满，请等待旧图片过期后再发送')
            tmp.write_bytes(revision.encode('ascii') + jpeg)
            tmp.replace(path)
        except OSError:
            raise ValueError('无法写入短时图片服务，未发送') from None
        finally:
            tmp.unlink(missing_ok=True)
    # Check the isolated service, not the configured external host (no outbound probe).
    client = HTTPConnection(HOST, PORT, timeout=2)
    try:
        client.request('HEAD', PREFIX + name)
        ready = client.getresponse().status == 200
    except Exception:
        ready = False
    finally:
        client.close()
    if not ready:
        path.unlink(missing_ok=True)
        raise ValueError('本机图片服务未就绪：请检查服务、运行账户和已保存设置。未发送钉钉消息。')
    return base + PREFIX + name


def revoke(home, url):
    name = url.rsplit('/', 1)[-1]
    if NAME.fullmatch(name):
        try:
            (spool(home) / name).unlink(missing_ok=True)
        except OSError:
            pass  # bounded by expiry even if deletion is unavailable


class ImageHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # URLs are bearer credentials; never write them to an access log.

    def _reply(self, status, body=b'', head=False):
        self.send_response_only(status)
        self.send_header('Cache-Control', 'private, no-store, max-age=0')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Length', str(len(body)))
        if status == 200:
            self.send_header('Content-Type', 'image/jpeg')
        self.end_headers()
        if body and not head:
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        self._reply(code, head=getattr(self, 'command', None) == 'HEAD')

    def _image(self, head):
        from .dingtalk_notify import current
        name = self.path.removeprefix(PREFIX)
        match = NAME.fullmatch(name) if self.path.startswith(PREFIX) else None
        if match and time.time() < int(match[1]):
            try:
                with (spool(self.server.home) / name).open('rb') as file:
                    data = file.read(32 + MAX_BYTES + 1)
                config = current(self.server.home)
                if (config and config.get('image_origin') and
                        data[:32] == config['revision'].encode('ascii') and
                        32 < len(data) <= 32 + MAX_BYTES and time.time() < int(match[1])):
                    return self._reply(200, data[32:], head)
            except (OSError, KeyError):
                pass
        self._reply(404, head=head)

    def do_GET(self):
        self._image(False)

    def do_HEAD(self):
        self._image(True)


class ImageServer(HTTPServer):
    def __init__(self, home, port=PORT):
        self.home = home
        self._next_purge = 0
        super().__init__((HOST, port), ImageHandler)

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(3)
        return conn, addr

    def service_actions(self):
        now = time.time()
        if now >= self._next_purge:
            self._next_purge = now + 60
            try:
                purge(spool(self.home), now)
            except OSError:
                pass  # expiry is checked on every request even if cleanup fails

    def handle_error(self, request, client_address):
        pass  # avoid stack traces with request information


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Isolated DingTalk evidence JPEG service (loopback only)')
    parser.add_argument('--state', type=Path, default=Path(__file__).resolve().parents[1] / 'local_state' / 'monitoring')
    args = parser.parse_args()
    with ImageServer(args.state.resolve()) as server:
        print(f'DingTalk image service listening on {HOST}:{PORT}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
