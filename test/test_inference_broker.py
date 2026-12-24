"""Deterministic scheduling and prefetch tests; no real video or model required."""
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from utils.inference_broker import AnalysisPipeline, InferenceBroker


class Engine:
    def __init__(self, model, history, hook=None, *, conf=.2):
        self.model, self.history, self.hook = model, history, hook
        self.conf, self.iou, self.cls_id, self.device = conf, .7, 0, 'gpu'

    def predict(self, frames):
        values = tuple(int(f.flat[0]) for f in frames)
        self.history.append((self.conf, values))
        if self.hook:
            self.hook(values)
        return list(values)


def frames(*values, shape=(8, 8, 3)):
    return [np.full(shape, v, dtype=np.uint8) for v in values]


class BrokerTests(unittest.TestCase):
    def broker(self, *, cap=3, peer=None):
        broker = InferenceBroker(Mock(), cap, 0, peer_live=peer)
        self.addCleanup(broker.thread.join, 2)
        self.addCleanup(broker.close)
        return broker

    def test_priority_compatibility_and_order_across_split_batches(self):
        broker = self.broker()
        log = []
        shared = object()
        engine = Engine(shared, log)
        other_conf = Engine(shared, log, conf=.9)
        with broker.condition:
            offline = broker.submit(engine, frames(10, 11, 12), False)
            a = broker.submit(engine, frames(1), True)
            different = broker.submit(other_conf, frames(2), True)
            b = broker.submit(engine, frames(3), True)
            different_size = broker.submit(engine, frames(4, shape=(8, 10, 3)), True)
        self.assertEqual(a.result(2)[0], [1])
        self.assertEqual(b.result(2)[0], [3])
        self.assertEqual(different.result(2)[0], [2])
        self.assertEqual(different_size.result(2)[0], [4])
        self.assertEqual(offline.result(2)[0], [10, 11, 12])
        self.assertEqual(log, [(.2, (1, 3)), (.9, (2,)), (.2, (4,)), (.2, (10, 11, 12))])

    def test_other_branch_live_holds_file_and_cancelled_requests_are_not_run(self):
        peer = SimpleNamespace(value=1)
        broker = self.broker(peer=peer)
        log = []
        engine = Engine(object(), log)
        offline = broker.submit(engine, frames(10, 11), False)
        cancelled = broker.submit(engine, frames(20), False)
        self.assertTrue(cancelled.cancel())
        self.assertEqual(broker.submit(engine, frames(1), True).result(2)[0], [1])
        # Even a compatible offline batch must retain its boundary.
        self.assertFalse(offline.done())
        remaining = broker.submit(engine, frames(30), False)
        with self.assertRaises(TimeoutError):
            remaining.result(.04)
        peer.value = 0
        self.assertEqual(offline.result(2)[0], [10, 11])
        self.assertEqual(remaining.result(2)[0], [30])
        self.assertEqual(log, [(.2, (1,)), (.2, (10, 11)), (.2, (30,))])

    def test_prepare_without_frames_progresses_while_peer_has_live_work(self):
        broker = self.broker(peer=SimpleNamespace(value=1))
        done = threading.Event()
        prepare = threading.Thread(target=lambda: (broker.prepare({}), done.set()), daemon=True)
        prepare.start()
        self.assertTrue(done.wait(2))
        broker.model.prepare.assert_called_once_with({})

    def test_error_fails_affected_batch_but_leaves_other_routes_runnable(self):
        broker = self.broker()
        def fault(values):
            if 0 in values:
                raise ValueError('bad input')
        engine = Engine(object(), [], fault)
        with self.assertRaisesRegex(ValueError, 'bad input'):
            broker.submit(engine, frames(0), True).result(2)
        self.assertEqual(broker.submit(engine, frames(2), True).result(2)[0], [2])

    def test_next_batch_runs_during_measurement_and_eof_waits_in_order(self):
        broker = self.broker(cap=2)
        second = threading.Event()
        log = []
        engine = Engine(object(), log, lambda ids: second.set() if ids == (3, 4) else None)
        inputs = queue.Queue()
        for i in range(1, 6):
            inputs.put(dict(frame=frames(i)[0], frame_id=i))
        inputs.put(None)
        pipeline = AnalysisPipeline(broker, engine, inputs, live=False, batch=2, stop_event=threading.Event())
        self.addCleanup(pipeline.close)
        first = pipeline.take()
        self.assertEqual(first[1:3], ([1, 2], False))
        self.assertTrue(second.wait(2))  # second forward while caller still holds first packet
        self.assertEqual(log, [(.2, (1, 2)), (.2, (3, 4))])
        self.assertEqual(pipeline.take()[1:3], ([3, 4], False))
        self.assertEqual(pipeline.take()[1:3], ([5], True))

    def test_stop_cancels_prefetch_without_stopping_broker(self):
        peer = SimpleNamespace(value=1)
        broker = self.broker(peer=peer)
        log = []
        engine = Engine(object(), log)
        inputs = queue.Queue()
        inputs.put(dict(frame=frames(7)[0]))
        stop = threading.Event()
        pipeline = AnalysisPipeline(broker, engine, inputs, live=False, batch=1, stop_event=stop)
        stop.set()
        pipeline.close()
        self.assertFalse(pipeline.thread.is_alive())
        peer.value = 0
        self.assertEqual(broker.submit(engine, frames(1), True).result(2)[0], [1])
        self.assertEqual(log, [(.2, (1,))])

    def test_tracker_ids_survive_concurrent_session_initialization_and_reset(self):
        from utils.inference import make_byte_tracker
        a = make_byte_tracker('bytetrack.yaml')
        self.assertEqual(a.track_class.next_id(), 1)
        b = make_byte_tracker('bytetrack.yaml')
        self.assertEqual(a.track_class.next_id(), 2)
        self.assertEqual(b.track_class.next_id(), 1)
        b.reset()
        self.assertEqual(a.track_class.next_id(), 3)
        self.assertEqual(b.track_class.next_id(), 1)
