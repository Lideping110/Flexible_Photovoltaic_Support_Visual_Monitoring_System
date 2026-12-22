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


# Never persist or forward raw MediaMTX output: it can contain camera credentials.
_SOURCE_ERROR = re.compile(rb'^\S+ \S+ ERR \[path ([a-z][a-z0-9]{0,31})\] \[RTSP source\] (.*)')
_SOURCE_HINTS = {
    400: '相机未接受取流请求（400），请核对 RTSP 路径和通道。',
    401: '相机认证失败（401），请核对 RTSP 用户名和密码。',
    403: '相机拒绝访问（403），请检查账号的实时预览权限。',
    404: '相机未找到主码流（404），请核对通道号、路径及大小写。',
    461: '相机不支持当前传输方式（461），请确认支持 RTSP over TCP。',
    503: '相机取流服务暂不可用（503），请检查出流状态和并发连接数。',
}


def _collect_source_errors(stream, cameras, problems):
    # Match only upstream main sources, never a reader's local DESCRIBE 404.
    with stream:
        while line := stream.readline(8192):
            match = _SOURCE_ERROR.match(line)
            if not match:
                continue
            name = match[1].decode('ascii')
            if name not in cameras:
                continue
            detail = match[2].lower()
            status = re.match(rb'bad status code: (\d{3})\b', detail)
            if status:
                hint = _SOURCE_HINTS.get(int(status[1]), '相机返回 RTSP 错误，请核对主码流配置。')
            elif b'timeout' in detail or b'timed out' in detail:
                hint = '相机响应超时，请检查网络、RTSP 端口及相机是否正在出流。'
            elif b'refused' in detail:
                hint = '相机拒绝连接，请检查 RTSP 服务及端口。'
            elif b'eof' in detail or b'reset by peer' in detail:
                hint = '相机连接中断，请检查 RTSP 服务、通道和并发连接数。'
            else:
                hint = '网关拉取主码流失败，请核对相机的 RTSP 地址及码流设置。'
            problems[name] = hint


@contextmanager
def running(devices, problems=None):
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
        proc = subprocess.Popen([exe, config], env=env, stdout=subprocess.PIPE if problems is not None else subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        reader = None
        try:
            if problems is not None:
                reader = threading.Thread(target=_collect_source_errors, args=(proc.stdout, cameras, problems), daemon=True)
                reader.start()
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
            if reader:
                reader.join(timeout=2)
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
