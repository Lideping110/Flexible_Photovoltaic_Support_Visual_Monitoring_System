"""Resident, same-host MQTT algorithm node. Only route jobs own model/RTSP resources."""
import argparse
from contextlib import contextmanager
import os
import signal
import subprocess
import threading
import time

from . import node_dispatch
from .persist import atomic_write_json, load_json

HEARTBEAT = 'algorithm-node.json'


def read_health(home, destination):
    report = load_json(home / HEARTBEAT) or {}
    if not isinstance(report, dict) or type(report.get('ts')) not in (int, float):
        report = {}
    age = time.time() - report.get('ts', 0)
    present = report.get('target') == destination and 0 <= age <= 12
    return dict(present=present, online=bool(present and report.get('connected')),
                active=report.get('active', 0) if present else 0)


@contextmanager
def singleton(home, name='algorithm-node.lock'):
    # File locks are released on crashes; a stale file does not block a restart.
    with (home / name).open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pid_running(pid):
    if not pid:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes as w
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.OpenProcess.argtypes = (w.DWORD, w.BOOL, w.DWORD)
        api.OpenProcess.restype = w.HANDLE
        api.WaitForSingleObject.argtypes = (w.HANDLE, w.DWORD)
        api.WaitForSingleObject.restype = w.DWORD
        api.CloseHandle.argtypes = (w.HANDLE,)
        handle = api.OpenProcess(0x100000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87  # absent PID; access denied is not proof of exit
        try:
            return api.WaitForSingleObject(handle, 0) != 0
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


class AlgorithmNode:
    def __init__(self, service, stop):
        self.service = service
        self.stop = stop
        self.jobs = {}
        self.lock = threading.Lock()
        self.boot = time.time()
        self.next_heartbeat = 0
        self.next_sweep = 0
        self.dispatch = node_dispatch.Dispatcher(service, service.destination,
                                                 not_before=self.boot, launch=self.launch)

    def launch(self, rid, source):
        with self.lock:
            if self.stop.is_set():
                raise OSError('Node is shutting down')
            if rid not in self.jobs:
                self.jobs[rid] = self.service.launch(rid, source)

    def finish_dead(self, rid):
        from .upload_queue import enqueue, recover
        folder = self.service.home / rid
        if folder.is_dir() and not recover(folder):
            return False
        with self.dispatch.connect() as db:
            db.lock_write('claim:' + rid)
            row = db.execute('SELECT ended FROM runs WHERE id=?', (rid,)).fetchone()
            if not row or row['ended'] is not None:
                return True
            if not folder.is_dir():
                db.execute("UPDATE runs SET status='failed',ended=?,note='算法任务目录不存在' WHERE id=?", (time.time(), rid))
                return True
            enqueue(folder, 'finish', ['failed', time.time()])
        return recover(folder)

    def tick(self, connected):
        now = time.monotonic()
        with self.lock:
            jobs = list(self.jobs.items())
        if now >= self.next_heartbeat:
            self.next_heartbeat = now + 2
            atomic_write_json(self.service.home / HEARTBEAT, dict(
                target=self.service.destination, ts=time.time(),
                connected=connected and not self.stop.is_set(), active=sum(p.poll() is None for _, p in jobs)))
        for rid, proc in jobs:
            try:
                if proc.poll() is not None and self.finish_dead(rid):
                    with self.lock:
                        self.jobs.pop(rid, None)
            except Exception as exc:
                print(f'[algorithm-node] {rid}: {type(exc).__name__}', flush=True)
        if now >= self.next_sweep:
            self.next_sweep = now + 10
            self.reconcile_old()

    def reconcile_old(self):
        with self.dispatch.connect() as db:
            rows = db.execute('''SELECT r.id,r.pid FROM runs r JOIN node_commands c ON r.id=c.run
                WHERE c.target=? AND c.action='start' AND c.phase IN ('accepted','started')
                AND r.started<? AND r.ended IS NULL''', (self.service.destination, self.boot)).fetchall()
        for row in rows:
            try:
                if not pid_running(row['pid']):
                    self.finish_dead(row['id'])
            except Exception as exc:
                print(f"[algorithm-node] {row['id']}: {type(exc).__name__}", flush=True)

    def shutdown(self):
        self.stop.set()
        (self.service.home / HEARTBEAT).unlink(missing_ok=True)
        with self.lock:
            jobs = list(self.jobs.items())
        live = []
        for rid, proc in jobs:
            if proc.poll() is None:
                live.append(proc)
                try:
                    (self.service.home / rid / 'STOP').touch()
                except OSError as exc:
                    print(f'[algorithm-node] {rid}: {type(exc).__name__}', flush=True)
        deadline = time.monotonic() + 65
        for proc in live:
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                print(f'[algorithm-node] process {proc.pid} did not stop before the deadline', flush=True)
            except OSError as exc:
                print(f'[algorithm-node] shutdown: {type(exc).__name__}', flush=True)


def main():
    from route_service import ROOT, RouteService, read_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    path = ROOT / 'local_state' / 'monitoring' / 'mqtt.yaml'
    settings = read_config(path) if path.is_file() else None
    if not isinstance(settings, dict) or settings.get('enabled') is not True or settings.get('mode') != 'split':
        raise RuntimeError('常驻算法服务需要 PostgreSQL 及 mqtt.yaml: enabled: true, mode: split')
    service = RouteService(args.config, require_postgres=True)
    service.destination = node_dispatch.target(settings['site'], settings['node'])
    service.split_node = True
    service.mqtt_results = settings.get('results') is True
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGBREAK', signal.SIGINT)):
        signal.signal(sig, lambda *_: stop.set())
    with singleton(service.home):
        (service.home / HEARTBEAT).unlink(missing_ok=True)
        node = AlgorithmNode(service, stop)
        client = node_dispatch.client_for(node.dispatch, settings, 'worker')
        print(f'[algorithm-node] {service.destination} 等待 MQTT 任务', flush=True)
        try:
            node_dispatch.serve(node.dispatch, client, stop, 'worker', node.tick)
        finally:
            node.shutdown()


if __name__ == '__main__':
    main()
