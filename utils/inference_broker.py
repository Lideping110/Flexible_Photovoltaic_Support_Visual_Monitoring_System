"""Bounded, branch-local inference scheduling and one-batch-ahead measurement."""
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, Queue
import threading
import os
import time

from .common import log


@dataclass(eq=False)
class Request:
    engine: object
    frames: list
    live: bool
    submitted: float = field(default_factory=time.monotonic)
    future: Future = field(default_factory=Future)
    results: list = field(default_factory=list)
    forward_s: float = 0.
    scheduled_s: float = 0.
    largest_batch: int = 0

    @property
    def key(self):
        engine = self.engine
        return (type(engine), id(engine.model), engine.conf, engine.iou, engine.cls_id,
                engine.device, self.frames[0].shape, self.frames[0].dtype)


class InferenceBroker:
    """Only the broker thread may call prepare/predict on the mutable backend."""
    def __init__(self, model, max_batch, window_s=.006, *, own_live=None, peer_live=None):
        self.model = model
        self.max_batch = max(1, int(max_batch))
        self.window_s = max(0., float(window_s))
        self.condition = threading.Condition()
        self.pending = deque()
        self.control = deque()
        self.closed = False
        self.own_live, self.peer_live = own_live, peer_live
        self.executing_since = None
        self.watchdog_stop = threading.Event()
        self.thread = threading.Thread(target=self._serve, name='inference-broker', daemon=True)
        self.thread.start()

    def watch_backend(self):
        """Native hangs cannot be interrupted by cancelling a Python Future."""
        while not self.watchdog_stop.wait(2):
            start = self.executing_since
            if start is not None and time.monotonic() - start > 120:
                log('resident', '推理后端无响应，重建本分支')
                os._exit(1)

    def prepare(self, cfg):
        future = Future()
        with self.condition:
            if self.closed:
                raise RuntimeError('推理调度已关闭')
            self.control.append((cfg, future, time.monotonic()))
            self.condition.notify()
        return future.result()

    def submit(self, engine, frames, live):
        request = Request(engine, frames, live)
        with self.condition:
            if self.closed:
                raise RuntimeError('推理调度已关闭')
            self.pending.append(request)
            if request.live and self.own_live is not None:
                self.own_live.value = 1
            self.condition.notify()
        return request.future

    def close(self):
        with self.condition:
            self.closed = True
            for request in self.pending:
                request.future.cancel()
            self.watchdog_stop.set()
            if self.own_live is not None:
                self.own_live.value = 0
            for _, future, _ in self.control:
                future.cancel()
            self.condition.notify_all()

    def _select(self):
        with self.condition:
            while not self.closed:
                self.pending = deque(r for r in self.pending if not r.future.cancelled())
                live = [r for r in self.pending if r.live]
                if self.own_live is not None:
                    self.own_live.value = int(bool(live))
                # Do not launch a new offline batch while a peer on the same
                # device has live work. A submitted kernel is never preempted.
                peer_busy = self.peer_live is not None and self.peer_live.value
                prepare_due = self.control and time.monotonic() - self.control[0][2] >= .5
                if self.control and (prepare_due or not (live or peer_busy)):
                    return ('prepare', self.control.popleft())
                if not self.pending:
                    self.condition.wait(.003 if self.control else None)
                    continue
                if peer_busy and not live:
                    self.condition.wait(.003)
                    continue
                first = live[0] if live else self.pending[0]
                key = first.key
                # Keep the original offline batch boundary (including its tail).
                # Changing batch size/order on OpenVINO can change boxes and propagate
                # through subpixel tracking and spectrum quality gates.
                compatible = [r for r in live if r.key == key] if live else [first]
                available = sum(len(r.frames) - len(r.results) for r in compatible)
                wait = first.submitted + self.window_s - time.monotonic()
                if live and available < self.max_batch and wait > 0:
                    self.condition.wait(wait)
                    continue
                picks, remaining = [], self.max_batch
                for r in compatible:
                    start = len(r.results)
                    count = min(len(r.frames) - start, remaining)
                    picks.append((r, r.frames[start:start + count]))
                    if start + count == len(r.frames):
                        self.pending.remove(r)
                    remaining -= count
                    if remaining == 0:
                        break
                return ('predict', picks)
        return None, None

    def _serve(self):
        while True:
            op, work = self._select()
            if op is None:
                return
            if op == 'prepare':
                cfg, future, _ = work
                self.executing_since = time.monotonic()
                try:
                    engine = self.model.prepare(cfg)
                    self.model.release_inputs()
                except Exception as exc:
                    future.set_exception(exc)
                else:
                    future.set_result(engine)
                finally:
                    self.executing_since = None
                continue
            frames = [frame for _, batch in work for frame in batch]
            start = self.executing_since = time.monotonic()
            try:
                results = work[0][0].engine.predict(frames)
                if len(results) != len(frames):
                    raise RuntimeError('推理结果与输入帧数量不符')
            except Exception as exc:
                with self.condition:
                    for request, _ in work:
                        if request in self.pending:
                            self.pending.remove(request)
                        if request.future.set_running_or_notify_cancel():
                            request.future.set_exception(exc)
            else:
                forward = time.monotonic() - start
                offset = 0
                for request, batch in work:
                    end = offset + len(batch)
                    if not request.results:
                        request.scheduled_s = start - request.submitted
                    request.results.extend(results[offset:end])
                    offset = end
                    request.forward_s += forward * len(batch) / len(frames)
                    request.largest_batch = max(request.largest_batch, len(frames))
                    if len(request.results) == len(request.frames) and request.future.set_running_or_notify_cancel():
                        request.future.set_result((request.results, request.forward_s,
                                                   request.scheduled_s, request.largest_batch))
            finally:
                self.model.release_inputs(work[0][0].engine.model)
                self.executing_since = None


class AnalysisPipeline:
    """One batch being measured, at most one more collecting/running/ready."""
    def __init__(self, broker, engine, frames, *, live, batch, stop_event):
        self.broker, self.engine, self.frames = broker, engine, frames
        self.live, self.batch, self.stop_event = live, batch, stop_event
        self.closed = threading.Event()
        self.ready = Queue(1)
        self.credit = threading.Semaphore(1)
        self.thread = threading.Thread(target=self._produce, name='analysis-prefetch', daemon=True)
        self.thread.start()

    def _stopping(self):
        return self.closed.is_set() or self.stop_event.is_set()

    def _produce(self):
        future = None
        try:
            started = None
            while not self._stopping():
                if not self.credit.acquire(timeout=.1):
                    continue
                if self._stopping():
                    break
                messages, eof = [], False
                before = time.monotonic()
                while len(messages) < self.batch and not self._stopping():
                    try:
                        msg = self.frames.get(timeout=.1) if not self.live or not messages else self.frames.get_nowait()
                    except Empty:
                        if self.live and messages:
                            break
                        continue
                    if msg is None:
                        eof = True
                        break
                    if started is None:
                        started = time.monotonic()
                    messages.append(msg)
                if self._stopping():
                    break
                stats = (0., 0., 0)
                collected = time.monotonic() - before
                results = []
                if messages:
                    future = self.broker.submit(self.engine, [m['frame'] for m in messages], self.live)
                    while not self._stopping():
                        try:
                            results, *stats = future.result(timeout=.1)
                            break
                        except TimeoutError:
                            if future.done():
                                raise
                    if self._stopping():
                        break
                self.ready.put_nowait((messages, results, eof, started, collected, stats))
                if eof:
                    return
        except Exception as exc:
            self.ready.put_nowait(exc)
        finally:
            if future is not None:
                future.cancel()

    def take(self):
        while not self._stopping():
            try:
                packet = self.ready.get(timeout=.1)
            except Empty:
                continue
            self.credit.release()
            if isinstance(packet, Exception):
                raise packet
            return packet
        return [], [], True, None, 0., (0., 0., 0)

    def close(self):
        self.closed.set()
        self.thread.join(1)
