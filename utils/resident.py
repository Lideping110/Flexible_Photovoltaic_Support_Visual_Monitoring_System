"""Branch-resident inference shared by managed streams and files."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import threading
import sys
import time
import traceback


_local = threading.local()


class TaskStream:
    """Installed once; redirection affects only the current job thread."""
    def __init__(self, fallback):
        self.fallback = fallback

    def __getattr__(self, name):
        return getattr(getattr(_local, 'output', self.fallback), name)


def task_thread(target, *, name):
    out = getattr(_local, 'output', None)

    def run():
        if out is not None:
            _local.output = out
        target()

    return threading.Thread(target=run, name=name, daemon=True)


@contextmanager
def task_log(path):
    with path.open('a', encoding='utf-8', buffering=1) as out, redirect_stdout(out), redirect_stderr(out):
        try:
            yield
        except BaseException:
            traceback.print_exc()
            raise


def child_setup(*, watch_owner=False):
    # NSSM may broadcast console events. Only AlgorithmNode coordinates STOP and drain.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    if watch_owner:
        # A native GPU crash can leave recorder/spectrum blocked on a partial IPC message.
        def watch():
            mp.parent_process().join()
            os._exit(1)
        threading.Thread(target=watch, daemon=True, name='owner-watch').start()


def model_stamp(path):
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    stamp = []
    for file in files:
        if file.is_file():
            stat = file.stat()
            stamp.append((str(file.resolve()), stat.st_size, stat.st_mtime_ns))
    return tuple(stamp)


class ResidentModel:
    """Cache only the backend. Each assignment gets a new inference wrapper and sessions."""
    def __init__(self, task, notify):
        self.task = task
        self.notify = notify
        self.model = self.key = None
        self.profiles = set()
        self.fixed_weights = False

    def prepare(self, cfg):
        from .common import log, select_model_weights
        from .inference import DetInference, SegInference
        marker = self.task == 'marker'
        cls = DetInference if marker else SegInference
        settings = cfg['models']['marker_det' if marker else 'pole_seg']
        weights = select_model_weights(settings, Path(cfg.get('_config_dir', '.')))
        key = (model_stamp(weights), settings.get('device'))
        runtime = cfg['runtime']
        guard = runtime.get('capture', {}).get('live_baseline') or {}
        width, height = guard.get('size') or runtime.get('file_size_px', (1920, 1080))
        batch = int(runtime['batch']['marker']['max_frames']) if marker else 1
        profile = width, height, batch
        tag = self.task + '-inf'
        if key != self.key:
            if self.fixed_weights and self.key is not None:
                raise ValueError('模型文件或设备已变更，请重启算法节点后应用')
            self.notify('loading')
            self.model = None
            self.profiles.clear()
        engine = cls.from_config(weights, settings, tag, model=self.model)
        if profile not in self.profiles:
            self.notify('warming')
            start = time.perf_counter()
            engine.warmup(height, width, batch=batch, strict=True)
            log(tag, f'常驻预热 {width}×{height} batch={batch} 用时 {time.perf_counter()-start:.3f}s')
            self.model, self.key = engine.model, key
            self.profiles.add(profile)
        else:
            log(tag, f'复用常驻模型 PID={os.getpid()} {width}×{height} batch={batch}，跳过预热')
        return engine

    def release_inputs(self, model=None):
        # Ultralytics' predictor otherwise retains the previous route's final images/masks.
        predictor = getattr(self.model if model is None else model, 'predictor', None)
        if predictor is not None:
            predictor.dataset = predictor.batch = predictor.results = predictor.plotted_img = None


def _serve(pipe, task, home, destination, initial, own_live, peer_live):
    child_setup(watch_owner=True)
    from .capture import configure_file_process
    from .common import is_realtime_source
    from .inference_broker import InferenceBroker
    from .supervisor import run
    from route_service import managed_run
    for key in list(os.environ):
        if key.startswith('PV_ALARM_') or key == 'PV_ANALYSIS_SOURCE':
            del os.environ[key]
    os.environ['PV_MANAGED_NODE_TARGET'] = destination or ''
    configure_file_process()
    sys.stdout, sys.stderr = TaskStream(sys.stdout), TaskStream(sys.stderr)
    send_lock = threading.Lock()

    def send(message):
        with send_lock:
            pipe.send(message)

    model = ResidentModel(task, send)
    cfg = initial['runtime']
    cap = cfg['batch']['marker']['max_frames'] if task == 'marker' else cfg['batch'].get('pole', {}).get('max_frames', 4)
    broker = InferenceBroker(model, cap, cfg['resident']['coalesce_ms'] / 1000,
                             own_live=own_live, peer_live=peer_live)
    threading.Thread(target=broker.watch_backend, name='backend-watch', daemon=True).start()
    broker.prepare(initial)
    model.fixed_weights = True
    model.notify = lambda state: None  # New shapes do not change branch readiness.
    send('ready')
    threads = set()

    def analyze(rid, source):
        folder = home / rid
        code = 1
        try:
            with (folder / 'run.log').open('a', encoding='utf-8', buffering=1) as out:
                _local.output = out
                try:
                    print(f'[resident] {task} PID={os.getpid()} run={rid}', flush=True)
                    code = managed_run(folder / 'config.yaml', partial(
                        run, resident=broker, task=task, source=source if is_realtime_source(source) else None))
                except Exception:
                    traceback.print_exc()
                finally:
                    del _local.output
        finally:
            send(('done', rid, code))

    try:
        while True:
            message = pipe.recv()
            if message is None:
                break
            rid, source = message
            threads = {t for t in threads if t.is_alive()}
            thread = threading.Thread(target=analyze, args=(rid, source), name='analysis-' + rid, daemon=True)
            threads.add(thread)
            thread.start()
    except EOFError:
        pass
    finally:
        broker.close()
        deadline = time.monotonic() + 2
        for thread in threads:
            thread.join(max(0, deadline - time.monotonic()))


class Assignment:
    """A job ends independently of the PID; never use process liveness as its completion."""
    def __init__(self, slot):
        self.slot = slot
        self.pid = slot.process.pid
        self.returncode = None

    def poll(self):
        if self.returncode is None:
            self.slot.refresh()
        return self.returncode

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while self.poll() is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.pid, timeout)
            time.sleep(0.05)
        return self.returncode


class ModelSlot:
    """One concurrent route host per branch. Never block dispatch on imports or model compilation."""
    def __init__(self, task, service, own_live=None, peer_live=None):
        self.task = task
        self.home = service.home
        self.destination = service.destination
        self.own_live, self.peer_live = own_live, peer_live
        runtime = service.base['runtime']
        resident_cfg = runtime.get('resident', {})
        self.capacity = max(1, min(32, int(resident_cfg.get('max_routes_per_branch', 8))))
        self.initial = dict(models=service.base['models'], runtime={'batch': runtime['batch'], 'resident': {
            'coalesce_ms': max(0., min(30., float(resident_cfg.get('coalesce_ms', 6))))}})
        self.process = self.pipe = None
        self.jobs = {}
        self.state = 'loading'
        self.retry = 0

    def maintain(self):
        self.refresh()
        if self.process is not None or time.monotonic() < self.retry:
            return
        ctx = mp.get_context('spawn')
        parent, child = ctx.Pipe()
        try:
            proc = ctx.Process(target=_serve, name=self.task + '-resident',
                               args=(child, self.task, self.home, self.destination, self.initial, self.own_live, self.peer_live))
            proc.start()
        except Exception:
            parent.close()
            self.state = 'error'
            self.retry = time.monotonic() + 30
            traceback.print_exc()
        else:
            self.process, self.pipe = proc, parent
            self.state = 'loading'
            self.started = time.monotonic()
        finally:
            child.close()

    def refresh(self):
        proc = self.process
        if proc is None:
            return
        try:
            while self.pipe.poll():
                event = self.pipe.recv()
                if isinstance(event, tuple):
                    _, rid, code = event
                    job = self.jobs.pop(rid, None)
                    if job is not None:
                        job.returncode = code
                    if self.state in ('ready', 'busy'):
                        self.state = 'busy' if self.jobs else 'ready'
                else:
                    self.state = 'busy' if event == 'ready' and self.jobs else event
        except (EOFError, OSError):
            self.state = 'error'
        if proc.is_alive():
            if self.state == 'error' or (self.state in ('loading', 'warming') and time.monotonic() - self.started > 180):
                print(f'[resident] {self.task} 模型加载或预热超时，终止常驻进程', flush=True)
                proc.terminate()
            return
        for job in self.jobs.values():
            job.returncode = 1
        self.jobs.clear()
        if self.own_live is not None:
            self.own_live.value = 0
        self.pipe.close()
        proc.close()
        self.process = self.pipe = None
        self.state = 'error'
        self.retry = time.monotonic() + 15
        print(f'[resident] {self.task} 常驻进程退出，15 秒后重建', flush=True)

    def submit(self, rid, source):
        self.refresh()
        if rid in self.jobs:
            return self.jobs[rid]
        if self.process is None or self.state == 'error' or len(self.jobs) >= self.capacity:
            return None
        try:
            self.pipe.send((rid, source))
        except OSError:
            self.state = 'error'
            return None
        job = self.jobs[rid] = Assignment(self)
        if self.state == 'ready':
            self.state = 'busy'
        return job

    def close(self):
        if not self.process:
            return
        try:
            self.pipe.send(None)
        except OSError:
            pass
        self.process.join(3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(3)
        self.pipe.close()
        self.process.close()
        self.process = self.pipe = None
        for job in self.jobs.values():
            job.returncode = 1
        self.jobs.clear()
        if self.own_live is not None:
            self.own_live.value = 0
