"""Single-host MediaMTX launcher. Only the gateway knows the camera URLs."""
from contextlib import contextmanager
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import yaml

HOME = Path(__file__).resolve().parent / 'local_state' / 'gateway'
REGISTRY = HOME / 'active.json'
RTSP = 'rtsp://127.0.0.1:18554/'
ALIAS = re.compile('(?!zzsub)[a-z][a-z0-9]{0,31}')
TTL = 120


def registry():
    try:
        return json.loads(REGISTRY.read_text('utf8'))
    except FileNotFoundError:
        return {'cameras': []}


def camera_id(url):
    if isinstance(url, str) and url.startswith(RTSP):
        name = url[len(RTSP):]
        if ALIAS.fullmatch(name):
            return name


def signature(key, path, expiry):
    return hmac.new(key.encode(), f'{path}:{expiry}'.encode(), hashlib.sha256).hexdigest()


def preview(camera, compatible=False, sub=False):
    state = registry()
    if not isinstance(camera, str) or camera not in state['cameras'] or type(compatible) is not bool:
        raise ValueError('主码流未登记或网关未启动')
    if type(sub) is not bool or (sub and camera not in state.get('subs', [])):
        raise ValueError('此设备未登记子码流')
    path = ('zzsub' if sub else '') + camera + ('_avc' if compatible else '')
    expiry = int(time.time()) + TTL
    ticket = f"{expiry}.{signature(state['key'], path, expiry)}"
    return {'path': path, 'ticket': ticket, 'ttl': TTL,
            'webrtc': 'http://127.0.0.1:18889', 'hls': 'http://127.0.0.1:18888'}


def authorized(req, state):
    path = req.get('path', '')
    source = path.removesuffix('_avc')
    if source not in state['cameras'] and source not in {'zzsub' + c for c in state.get('subs', [])}:
        return False
    if req.get('protocol') == 'rtsp':
        # The RTSP listener is loopback only. Browser tokens never authorize publishing.
        return req.get('ip') == '127.0.0.1' and (req.get('action') == 'read' or
                (req.get('action') == 'publish' and path.endswith('_avc')))
    if req.get('action') != 'read' or req.get('protocol') not in ('webrtc', 'hls'):
        return False
    ticket = parse_qs(req.get('query', '')).get('ticket', [''])[0]
    expires, _, mac = ticket.partition('.')
    if not re.fullmatch(r'[0-9]{10}', expires) or not 0 < int(expires) - time.time() <= TTL:
        return False
    return mac.isascii() and hmac.compare_digest(mac, signature(state['key'], path, expires))


class Auth(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        allowed = False
        try:
            size = int(self.headers.get('Content-Length', 0))
            if self.path == '/auth' and 0 < size <= 16384:
                allowed = authorized(json.loads(self.rfile.read(size)), self.server.state)
        except (ValueError, TypeError, AttributeError):
            pass
        self.send_response(204 if allowed else 403)
        self.end_headers()


def configuration(cameras, subs=()):
    paths = {}
    for name in cameras:
        if not ALIAS.fullmatch(name):
            raise ValueError('摄像头编号仅支持小写字母开头的字母数字组合')
        # Source URLs are supplied via MTX_PATHS_<name>_SOURCE, never written to YAML.
        paths[name] = {'sourceOnDemand': False}
        if name in subs:
            paths['zzsub' + name] = {'sourceOnDemand': True, 'sourceOnDemandCloseAfter': '6s'}
    for name in list(paths):
        # One shared, on-demand compatibility branch, without resizing or frame sampling.
        paths[name + '_avc'] = {
            'runOnDemand': f'ffmpeg -nostdin -v error -rtsp_transport tcp -i {RTSP}{name} '
                           '-an -c:v libx264 -pix_fmt yuv420p -preset ultrafast -tune zerolatency '
                           f'-threads 3 -bf 0 -g 25 -f rtsp -rtsp_transport tcp {RTSP}{name}_avc',
            'runOnDemandRestart': True, 'runOnDemandStartTimeout': '16s',
            'runOnDemandCloseAfter': '4s'}
    return dict(logLevel='warn', logDestinations=['stdout'], api=False, metrics=False,
                pprof=False, playback=False, moq=False, srt=False, rtmp=False,
                authMethod='http', authHTTPAddress='http://127.0.0.1:18990/auth',
                rtspTransports=['tcp'], rtspAddress='127.0.0.1:18554',
                webrtcAddress='127.0.0.1:18889', webrtcLocalUDPAddress='127.0.0.1:18189',
                webrtcIPsFromInterfaces=False, webrtcAdditionalHosts=['127.0.0.1'],
                hlsAddress='127.0.0.1:18888', hlsVariant='fmp4', hlsSegmentCount=4,
                hlsSegmentDuration='1s', hlsMuxerCloseAfter='8s',
                pathDefaults={'rtspTransport': 'tcp', 'record': False}, paths=paths)


@contextmanager
def running(devices):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('MTX_', 'PV_'))}
    cameras = sorted(devices)
    subs = [name for name in cameras if devices[name].get('sub')]
    for name, item in devices.items():
        env[f'MTX_PATHS_{name.upper()}_SOURCE'] = item['main']
        if name in subs:
            env[f'MTX_PATHS_ZZSUB{name.upper()}_SOURCE'] = item['sub']
    if not cameras:
        raise ValueError('尚未设置 PV_CAMERA_<设备编号> 主码流环境变量')
    exe = os.environ.get('PV_MEDIAMTX') or shutil.which('mediamtx') or HOME / 'v1.22.1/mediamtx.exe'
    if not Path(exe).is_file() or not shutil.which('ffmpeg'):
        raise ValueError('请安装 MediaMTX 和 FFmpeg，或指定 PV_MEDIAMTX 可执行文件')
    HOME.mkdir(exist_ok=True, parents=True)
    with ThreadingHTTPServer(('127.0.0.1', 18990), Auth) as auth:
        auth.state = dict(cameras=cameras, subs=subs, key=secrets.token_hex(32))
        threading.Thread(target=auth.serve_forever, daemon=True).start()
        config = HOME / 'main.yml'
        config.write_text(yaml.safe_dump(configuration(cameras, subs)), 'utf8')
        proc = subprocess.Popen([exe, config], env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            time.sleep(1)
            if proc.poll() is not None:
                raise RuntimeError('MediaMTX 启动失败，请检查配置、版本和端口占用')
            tmp = REGISTRY.with_suffix('.tmp')
            with tmp.open('w', encoding='utf8') as f:
                os.chmod(tmp, 0o600)
                json.dump(auth.state, f)
            tmp.replace(REGISTRY)
            yield proc
        finally:
            REGISTRY.unlink(missing_ok=True)
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=8)
            auth.shutdown()


def launch():
    devices = {}
    for k, url in os.environ.items():
        if k.startswith('PV_CAMERA_'):
            name = k.removeprefix('PV_CAMERA_').lower()
            if not ALIAS.fullmatch(name) or urlsplit(url).scheme not in ('rtsp', 'rtsps') or not urlsplit(url).hostname:
                raise ValueError('请检查 PV_CAMERA_ 设备编号及主码流配置')
            devices[name] = {'main': url}
    with running(devices) as proc:
        print('MediaMTX 主码流：' + ', '.join(sorted(devices)), flush=True)
        try:
            while proc.poll() is None:
                time.sleep(1)
            raise RuntimeError('MediaMTX 已退出')
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    import argparse
    import getpass
    parser = argparse.ArgumentParser(description='本机主码流网关')
    parser.add_argument('--camera', action='append', default=[], help='设备编号，可多次指定；交互输入主码流地址')
    args = parser.parse_args()
    for camera in args.camera:
        if not ALIAS.fullmatch(camera):
            parser.error('设备编号应为小写字母开头的字母数字组合')
        os.environ['PV_CAMERA_' + camera.upper()] = getpass.getpass(f'{camera} 主码流地址（不回显）：')
    launch()
