"""Single-owner file inference. Only job IDs and lifecycle messages cross the node pipe."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import traceback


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
        self.model = self.key = self.profile = None

    def prepare(self, cfg):
        from .common import log, select_model_weights
        from .inference import DetInference, SegInference
        marker = self.task == 'marker'
        cls = DetInference if marker else SegInference
        settings = cfg['models']['marker_det' if marker else 'pole_seg']
        weights = select_model_weights(settings, Path(cfg.get('_config_dir', '.')))
        key = (model_stamp(weights), settings.get('device'))
        runtime = cfg['runtime']
        width, height = runtime.get('file_size_px', (1920, 1080))
        batch = int(runtime['batch']['marker']['max_frames']) if marker else 1
        profile = width, height, batch
        tag = self.task + '-inf'
        if key != self.key:
            self.notify('loading')
            self.model = self.profile = None
        engine = cls.from_config(weights, settings, tag, model=self.model)
        if profile != self.profile:
            self.notify('warming')
            start = time.perf_counter()
            engine.warmup(height, width, batch=batch, strict=True)
            log(tag, f'常驻预热 {width}×{height} batch={batch} 用时 {time.perf_counter()-start:.3f}s')
            self.model, self.key, self.profile = engine.model, key, profile
        else:
            log(tag, f'复用常驻模型 PID={os.getpid()} {width}×{height} batch={batch}，跳过预热')
        if runtime.get('managed_run'):
            self.notify('busy')
        return engine

    def release_inputs(self):
        # Ultralytics' predictor otherwise retains the previous route's final images/masks.
        predictor = getattr(self.model, 'predictor', None)
        if predictor is not None:
            predictor.dataset = predictor.batch = predictor.results = predictor.plotted_img = None


def _serve(pipe, task, home, destination, initial):
    child_setup()
    from .capture import configure_file_process
    from .supervisor import run
    from route_service import managed_run
    for key in list(os.environ):
        if key.startswith('PV_ALARM_') or key == 'PV_ANALYSIS_SOURCE':
            del os.environ[key]
    os.environ['PV_MANAGED_NODE_TARGET'] = destination or ''
    configure_file_process()
    model = ResidentModel(task, pipe.send)
    model.prepare(initial)
    model.release_inputs()
    pipe.send('ready')
    while True:
        try:
            rid = pipe.recv()
        except EOFError:
            return
        if rid is None:
            return
        folder = home / rid
        try:
            with task_log(folder / 'run.log'):
                print(f'[resident] {task} PID={os.getpid()} run={rid}', flush=True)
                code = managed_run(folder / 'config.yaml', partial(run, resident=model))
                model.release_inputs()
        finally:
            # A failure during spawn may precede the supervisor's own cleanup.
            for child in mp.active_children():
                child.terminate()
                child.join(3)
        if code:
            # Never reuse after a failed task (e.g. native decoder or GPU failure).
            raise SystemExit(code)
        pipe.send('ready')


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
    """One serial owner per branch. Never block dispatch on imports or model compilation."""
    def __init__(self, task, service):
        self.task = task
        self.home = service.home
        self.destination = service.destination
        self.initial = dict(models=service.base['models'], runtime={'batch': service.base['runtime']['batch']})
        self.process = self.pipe = self.job = None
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
                               args=(child, self.task, self.home, self.destination, self.initial))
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
                state = self.pipe.recv()
                # A new input size/device can require a fresh warmup hours after
                # startup. Bound that phase, not the duration of video analysis.
                if state in ('loading', 'warming') and self.state not in ('loading', 'warming'):
                    self.started = time.monotonic()
                self.state = state
                if self.state == 'ready' and self.job:
                    self.job.returncode = 0
                    self.job = None
        except (EOFError, OSError):
            self.state = 'error'
        if proc.is_alive():
            if self.state in ('loading', 'warming') and time.monotonic() - self.started > 180:
                print(f'[resident] {self.task} 模型加载或预热超时，终止常驻进程', flush=True)
                proc.terminate()
            return
        if self.job:
            self.job.returncode = 1
            self.job = None
        self.pipe.close()
        proc.close()
        self.process = self.pipe = None
        self.state = 'error'
        self.retry = time.monotonic() + 15
        print(f'[resident] {self.task} 常驻进程退出，15 秒后重建', flush=True)

    def submit(self, rid):
        self.refresh()
        if self.state != 'ready' or self.job:
            return None
        try:
            self.pipe.send(rid)
        except OSError:
            self.state = 'error'
            return None
        self.job = Assignment(self)
        self.state = 'busy'
        return self.job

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
