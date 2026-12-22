"""Resident, same-host PostgreSQL algorithm node. Dedicated children own models and RTSP resources."""
import argparse
from contextlib import contextmanager
import os
import multiprocessing as mp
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
    health = dict(present=present, online=bool(present and report.get('connected')),
                  active=report.get('active', 0) if present else 0)
    if present and report.get('models'):
        health['models'] = report['models']
    return health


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
        self.models = {}
        self.lock = threading.Lock()
        self.boot = time.time()
        self.next_heartbeat = 0
        self.next_sweep = 0
        self.dispatch = node_dispatch.Dispatcher(service, service.destination,
                                                 not_before=self.boot, launch=self.launch)

    def start_models(self):
        from .resident import ModelSlot
        keys = {'marker': 'marker_det', 'pole': 'pole_seg'}
        settings = self.service.base['models']
        devices = {task: settings[key].get('device', 'intel:gpu' if task == 'marker' else 'cpu')
                   for task, key in keys.items() if settings.get(key)}
        # Lockless single-writer flags: a crashed child cannot leave a shared lock held.
        flags = {task: mp.get_context('spawn').RawValue('i', 0) for task in devices}
        for task, device in devices.items():
            peer = next((flags[k] for k in devices if k != task and devices[k] == device), None)
            self.models[task] = ModelSlot(task, self.service, flags[task], peer)
        self.maintain_models()

    def maintain_models(self):
        for slot in self.models.values():
            try:
                slot.maintain()
            except Exception as exc:
                print(f'[algorithm-node] {slot.task} 常驻进程异常: {type(exc).__name__}', flush=True)

    def launch(self, rid, source, task=None):
        with self.lock:
            if self.stop.is_set():
                raise OSError('Node is shutting down')
            if rid not in self.jobs:
                slot = self.models.get(task)
                if slot is None:
                    raise ValueError('未配置该分支的常驻模型')
                job = slot.submit(rid, source)
                if job is None:
                    raise OSError('常驻模型不可用或路数已达上限')
                self.jobs[rid] = job

    def finish_dead(self, rid):
        from .upload_queue import FILE, enqueue, recover
        folder = self.service.home / rid
        # A worker may die before the recorder even creates its upload queue.
        if (folder / FILE).exists() and not recover(folder):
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
        self.maintain_models()
        with self.lock:
            jobs = list(self.jobs.items())
        for rid, proc in jobs:
            try:
                if proc.poll() is not None and self.finish_dead(rid):
                    with self.lock:
                        self.jobs.pop(rid, None)
            except Exception as exc:
                print(f'[algorithm-node] {rid}: {type(exc).__name__}', flush=True)
        if connected and now >= self.next_sweep:
            self.reconcile_old()
            self.dispatch.expire_unclaimed()
            self.next_sweep = now + 10
        if now >= self.next_heartbeat or not connected:
            self.next_heartbeat = now + 2
            atomic_write_json(self.service.home / HEARTBEAT, dict(
                target=self.service.destination, ts=time.time(),
                models={k: slot.state for k, slot in self.models.items()},
                connected=connected and not self.stop.is_set(), active=sum(p.poll() is None for _, p in jobs)))

    def serve(self):
        while not self.stop.is_set():
            try:
                self.dispatch.poll()
                self.tick(True)
            except Exception as exc:
                print(f'[algorithm-node] PostgreSQL 调度暂不可用: {type(exc).__name__}', flush=True)
                self.tick(False)
                self.next_heartbeat = 0
                if self.stop.wait(2):
                    break
                continue
            self.stop.wait(1)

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

        for slot in self.models.values():
            slot.close()


def main():
    from route_service import RouteService
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    args = parser.parse_args()
    service = RouteService(args.config, require_postgres=True)
    service.destination = node_dispatch.LOCAL_NODE
    service.split_node = True
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, 'SIGBREAK', signal.SIGINT)):
        signal.signal(sig, lambda *_: stop.set())
    with singleton(service.home):
        (service.home / HEARTBEAT).unlink(missing_ok=True)
        node = AlgorithmNode(service, stop)
        print('[algorithm-node] 等待 PostgreSQL 任务', flush=True)
        try:
            node.start_models()
            node.serve()
        finally:
            node.shutdown()


if __name__ == '__main__':
    main()
