"""Windows single-station camera inventory and MediaMTX lifecycle."""
import ctypes
import ipaddress
import json
import os
import secrets
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import media_gateway as media


def protect(data, decrypt=False):
    """User-scoped Windows DPAPI. Never fall back to plaintext storage."""
    if os.name != 'nt':
        raise OSError('Windows DPAPI required')

    class Blob(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('data', ctypes.c_void_p)]

    buf = ctypes.create_string_buffer(data)
    src, dst = Blob(len(data), ctypes.addressof(buf)), Blob()
    crypt = ctypes.windll.crypt32
    fn = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(dst.data, dst.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dst.data))


def address(value):
    if isinstance(value, str) and value.lower().startswith((r'rtsp\:', r'rtsps\:')):
        raise ValueError('地址应以 rtsp:// 或 rtsps:// 开头，冒号前不要加反斜杠')
    try:
        if not isinstance(value, str) or len(value) > 2048 or any(ord(c) <= 32 for c in value):
            raise ValueError
        u = urlsplit(value)
        ip = ipaddress.ip_address(u.hostname)
        if (u.scheme not in ('rtsp', 'rtsps') or u.fragment or u.port == 0 or
                ip.version != 4 or not any(ip in ipaddress.ip_network(n) for n in
                ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16'))):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError('请填写使用局域网 IPv4 地址的完整 RTSP 或 RTSPS 地址') from None
    return value


def ready(name):
    # DESCRIBE reads the existing gateway stream metadata, not another camera session.
    try:
        with socket.create_connection(('127.0.0.1', 18554), timeout=1.5) as sock:
            sock.sendall(f'DESCRIBE {media.RTSP}{name} RTSP/1.0\r\nCSeq: 1\r\nAccept: application/sdp\r\n\r\n'.encode())
            with sock.makefile('rb') as f:
                return f.readline(256).startswith(b'RTSP/1.0 200 ')
    except OSError:
        return False


class CameraManager:
    def __init__(self, home=media.HOME):
        self.file = Path(home) / 'cameras.dpapi'
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.devices, self.online, self.problems = {}, {}, {}
        self.runtime = self.proc = self.thread = None
        self.error = ''
        self.revision = secrets.token_hex(12)
        self.unreadable = False

    def start(self):
        with self.lock:
            try:
                if self.file.exists():
                    self.devices = json.loads(protect(self.file.read_bytes(), True))
            except (OSError, ValueError):
                self.unreadable = True
                self.error = '无法解密设备清单，请使用原 Windows 账户或恢复备份。已禁止覆盖。'
                return
            self._restore()
            self.thread = threading.Thread(target=self._monitor, daemon=True)
            self.thread.start()

    def _replace(self, devices):
        if self.runtime:
            old, self.runtime, self.proc = self.runtime, None, None
            old.__exit__(None, None, None)
        self.online.clear()
        self.problems = {}  # Isolate reports from the previous gateway process.
        if devices:
            runtime = media.running(devices, problems=self.problems)
            self.proc = runtime.__enter__()
            self.runtime = runtime
        self.error = ''

    def _restore(self):
        try:
            self._replace(self.devices)
        except Exception:
            self.error = '网关未启动，检查 MediaMTX、FFmpeg 和端口占用；系统将自动重试。'

    def _monitor(self):
        while not self.stop.wait(5):
            with self.lock:
                if self.devices and (not self.proc or self.proc.poll() is not None):
                    self._restore()
                proc, names = self.proc, list(self.devices)
            if proc:
                for name in names:
                    if self.stop.is_set():
                        return
                    ok = ready(name)
                    with self.lock:
                        if self.proc is proc:
                            self.online[name] = ok
                            if ok:
                                self.problems.pop(name, None)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        with self.lock:
            self._replace({})

    def snapshot(self):
        with self.lock:
            devices = []
            for name, source in sorted(self.devices.items()):
                device = dict(id=name, sub=bool(source.get('sub')), online=self.online.get(name))
                if not device['online'] and (reason := self.problems.get(name)):
                    device.update(online=False, reason=reason)
                devices.append(device)
            return dict(revision=self.revision, error=self.error, read_only=self.unreadable, devices=devices)

    def change(self, data):
        with self.lock:
            if self.unreadable or self.stop.is_set():
                raise ValueError('设备清单暂不可修改')
            if data.get('revision') != self.revision:
                raise ValueError('设备清单已更新，请刷新后重试')
            name, action = data.get('id'), data.get('action')
            if not isinstance(name, str) or not media.ALIAS.fullmatch(name):
                raise ValueError('设备号需为小写字母开头的 1–32 位字母数字，不能以 zzsub 开头')
            devices = self.devices.copy()
            if action not in ('add', 'edit', 'delete') or (name in devices) == (action == 'add'):
                raise ValueError('设备已存在或操作无效，请刷新清单')
            if action == 'delete':
                del devices[name]
            else:
                old = devices.get(name, {})
                main = address(data.get('main') or old.get('main'))
                sub = '' if data.get('removeSub') is True else data.get('sub') or old.get('sub', '')
                if sub and (address(sub) == main or urlsplit(sub).hostname != urlsplit(main).hostname):
                    raise ValueError('子码流必须是同一台摄像头的另一路地址')
                devices[name] = dict(main=main, sub=sub)
            if devices == self.devices:
                return self.snapshot()
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix('.tmp-' + secrets.token_hex(6))
            try:
                tmp.write_bytes(protect(json.dumps(devices).encode()))
                try:
                    self._replace(devices)
                    tmp.replace(self.file)
                except Exception:
                    self._restore()
                    raise ValueError('保存失败，未更改清单。请检查目录权限、网关依赖和独立网关端口占用') from None
            finally:
                tmp.unlink(missing_ok=True)
            self.devices = devices
            self.revision = secrets.token_hex(12)
            return self.snapshot()


class CameraMailbox:
    """Single dashboard and gateway, running as the same Windows deployment account.

    Pending -> claimed is atomic. The claimed marker blocks new analysis even if
    the dashboard disconnects or restarts before the gateway finishes applying.
    """
    def __init__(self, home):
        self.pending = home / 'camera-change.dpapi'
        self.claimed = home / 'camera-change-running.dpapi'
        self.reply = home / 'camera-change-result.json'

    def busy(self):
        # Check in transfer order so a concurrent rename cannot hide the request.
        return self.pending.exists() or self.claimed.exists()

    def submit(self, data):
        from utils.persist import load_json
        if self.busy():
            raise ValueError('网关正在应用上一次变更，请稍后刷新清单')
        request = secrets.token_hex(16)
        tmp = self.pending.with_suffix('.tmp-' + request)
        try:
            tmp.write_bytes(protect(json.dumps(dict(id=request, expires=time.monotonic()+10,
                                                    data=data)).encode()))
            tmp.replace(self.pending)
            deadline = time.monotonic() + 40
            while time.monotonic() < deadline:
                result = load_json(self.reply) or {}
                if result.get('id') == request:
                    if 'error' in result:
                        raise ValueError(result['error'])
                    return result['inventory']
                if not self.busy():
                    # Check again: the gateway may have published the reply after our read.
                    result = load_json(self.reply) or {}
                    if result.get('id') != request:
                        break
                    continue
                time.sleep(.1)
            raise ValueError('未收到网关确认，请先刷新设备清单核对结果，不要直接重试')
        finally:
            tmp.unlink(missing_ok=True)
            # Only this dashboard request can submit while it holds gateway_lock.
            # If already claimed, leave the gateway's in-flight marker untouched.
            self.pending.unlink(missing_ok=True)

    def consume(self, manager):
        from utils.persist import atomic_write_json
        try:
            self.pending.replace(self.claimed)
        except (FileNotFoundError, PermissionError):
            return
        try:
            try:
                with self.claimed.open('rb') as f:
                    raw = f.read(256 * 1024 + 1)
                if len(raw) > 256 * 1024:
                    return
                envelope = json.loads(protect(raw, decrypt=True))
                request, expires, data = envelope['id'], envelope['expires'], envelope['data']
                if not isinstance(request, str) or not isinstance(data, dict):
                    return
                if not 0 < expires - time.monotonic() <= 10:
                    return
            except (OSError, ValueError, KeyError, TypeError):
                return
            try:
                result = dict(inventory=manager.change(data))
            except ValueError as exc:
                result = dict(error=str(exc))  # CameraManager reports user-safe validation errors.
            except Exception:
                result = dict(error='网关未能应用变更，请刷新清单并检查网关服务')
            atomic_write_json(self.reply, dict(result, id=request))
        finally:
            self.claimed.unlink(missing_ok=True)


class ExternalCameraManager:
    """Proxy to the independent gateway, without reading its DPAPI camera file."""
    def __init__(self, home=None):
        self.home = Path(home) if home is not None else media.HOME
        self.mailbox = CameraMailbox(self.home)

    def busy(self):
        return self.mailbox.busy()

    def snapshot(self):
        from utils.persist import load_json
        payload = load_json(self.home / 'gateway-service.json') or {}
        if not 0 <= time.time() - payload.get('ts', 0) <= 12:
            return dict(devices=[], read_only=True, error='独立媒体网关未在线，请检查 NSSM 服务。')
        if 'read_only' not in payload:
            return dict(payload, read_only=True, error='独立媒体网关尚未加载管理功能，请重启网关服务。')
        return payload

    def change(self, data):
        if self.busy():
            raise ValueError('网关正在应用上一次变更，请稍后刷新清单')
        view = self.snapshot()
        if view['read_only']:
            raise ValueError(view.get('error') or '设备清单暂不可修改')
        return self.mailbox.submit(data)


def serve_gateway():
    import signal
    from utils.algorithm_node import singleton
    from utils.persist import atomic_write_json
    media.HOME.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGBREAK', signal.SIGINT)):
        signal.signal(sig, lambda *_: stop.set())
    path = media.HOME / 'gateway-service.json'
    with singleton(media.HOME, 'gateway-service.lock'):
        mailbox = CameraMailbox(media.HOME)
        mailbox.claimed.unlink(missing_ok=True)  # A dead gateway can no longer apply this request.
        mailbox.pending.unlink(missing_ok=True)
        manager = CameraManager()
        try:
            manager.start()
            heartbeat = 0
            while not stop.is_set():
                if time.monotonic() >= heartbeat or mailbox.pending.exists():
                    mailbox.consume(manager)
                    atomic_write_json(path, dict(manager.snapshot(), ts=time.time()))
                    heartbeat = time.monotonic() + 2
                stop.wait(.2)
        finally:
            path.unlink(missing_ok=True)
            manager.close()


if __name__ == '__main__':
    serve_gateway()
