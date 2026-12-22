"""Model lifetime, per-job isolation and dispatch, without a GPU or a database."""
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from utils.algorithm_node import AlgorithmNode, read_health
from utils.resident import ModelSlot, ResidentModel


class ResidentTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.weights = self.home / 'model.pt'
        self.weights.write_bytes(b'first')
        self.settings = dict(weights=str(self.weights), device='cpu', confidence=0.2)
        self.cfg = dict(models={'marker_det': self.settings, 'pole_seg': self.settings},
                        runtime={'batch': {'marker': {'max_frames': 8}}})
        self.service = SimpleNamespace(home=self.home, destination='test', base=self.cfg, launch=Mock())
        self.yolo = Mock(side_effect=lambda path: Mock())
        self.enterContext(patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=self.yolo)))

    def test_reuse_backend_not_inputs_thresholds_or_batch_fallback(self):
        notify = Mock()
        resident = ResidentModel('marker', notify)
        first = resident.prepare(self.cfg)
        self.assertEqual(notify.call_args_list, [call('loading'), call('warming')])
        frames = first.model.predict.call_args.kwargs['source']
        self.assertEqual((len(frames), frames[0].shape), (8, (1080, 1920, 3)))
        first._batch_ok = False
        resident.release_inputs()
        self.assertIsNone(first.model.predictor.results)
        self.assertIsNone(first.model.predictor.dataset)
        self.settings.update(confidence=0.64, iou=0.5, class_id=2)
        second = resident.prepare(self.cfg)
        self.assertIs(second.model, first.model)
        self.assertTrue(second._batch_ok)
        self.assertEqual((second.conf, second.iou, second.cls_id), (0.64, 0.5, 2))
        self.assertEqual(first.model.predict.call_count, 1)
        self.cfg['runtime'].update(file_size_px=[640, 480])
        self.cfg['runtime']['batch']['marker']['max_frames'] = 4
        self.assertIs(resident.prepare(self.cfg).model, first.model)
        frames = first.model.predict.call_args.kwargs['source']
        self.assertEqual((len(frames), frames[0].shape), (4, (480, 640, 3)))
        self.settings['device'] = 'intel:gpu'
        third = resident.prepare(self.cfg)
        self.assertIsNot(third.model, first.model)
        self.weights.write_bytes(b'replacement')
        self.assertIsNot(resident.prepare(self.cfg).model, third.model)
        self.assertEqual(self.yolo.call_count, 3)

    def test_warmup_failure_does_not_advertise_a_ready_model(self):
        model = Mock()
        model.predict.side_effect = RuntimeError('no device')
        self.yolo.side_effect = lambda path: model
        resident = ResidentModel('pole', Mock())
        with self.assertRaisesRegex(RuntimeError, 'no device'):
            resident.prepare(self.cfg)
        self.assertIsNone(resident.model)
        self.assertEqual(len(model.predict.call_args.kwargs['source']), 1)

    def slot(self):
        slot = ModelSlot('marker', self.service)
        slot.process = Mock(pid=123)
        slot.process.is_alive.return_value = True
        slot.pipe, child = mp.Pipe()
        self.addCleanup(slot.pipe.close)
        self.addCleanup(child.close)
        child.send('ready')
        return slot, child

    def test_completion_is_per_run_and_crash_retires_only_the_active_job(self):
        slot, child = self.slot()
        first = slot.submit('a')
        self.assertEqual(child.recv(), 'a')
        self.assertIsNone(slot.submit('b'))
        child.send('ready')
        second = slot.submit('b')
        self.assertEqual(first.poll(), 0)
        self.assertEqual(second.pid, first.pid)
        self.assertEqual(child.recv(), 'b')
        self.assertIsNone(second.poll())
        slot.process.is_alive.return_value = False
        self.assertEqual(second.poll(), 1)
        self.assertEqual(first.poll(), 0)
        self.assertIsNone(slot.submit('c'))
        self.assertEqual(slot.state, 'error')
        with patch('utils.resident.mp.get_context') as context:
            slot.maintain()
            context.assert_not_called()
            slot.retry = 0
            context.return_value.Pipe.return_value = (Mock(), Mock())
            slot.maintain()
            context.return_value.Process.return_value.start.assert_called_once()
            self.assertEqual(slot.state, 'loading')

    def test_warmup_deadline_restarts_per_profile_and_never_limits_analysis(self):
        slot, child = self.slot()
        job = slot.submit('a')
        child.recv()
        with patch('utils.resident.time.monotonic') as clock:
            slot.started = 0
            clock.return_value = 400
            child.send('warming')
            self.assertIsNone(job.poll())
            clock.return_value = 410
            child.send('busy')
            self.assertIsNone(job.poll())
            clock.return_value = 950
            self.assertIsNone(job.poll())
            child.send('ready')
            self.assertEqual(job.poll(), 0)
            next_job = slot.submit('b')
            child.recv()
            child.send('loading')
            self.assertIsNone(next_job.poll())
            slot.process.terminate.assert_not_called()
            clock.return_value += 181
            next_job.poll()
            slot.process.terminate.assert_called_once()
            slot.process.is_alive.return_value = False
            self.assertEqual(next_job.poll(), 1)

    def test_live_and_concurrent_tasks_use_dedicated_processes(self):
        slot, child = self.slot()
        node = AlgorithmNode(self.service, threading.Event())
        node.models['marker'] = slot
        node.reconcile_old = Mock()
        node.dispatch.expire_unclaimed = Mock()
        self.service.launch.return_value.poll.return_value = None
        node.launch('live', 'rtsp://camera', 'marker')
        node.launch('one', 'first.mp4', 'marker')
        node.launch('one', 'first.mp4', 'marker')
        node.launch('two', 'second.mp4', 'marker')
        self.assertEqual(child.recv(), 'one')
        self.assertFalse(child.poll())
        self.assertEqual(self.service.launch.call_args_list,
                         [call('live', 'rtsp://camera'), call('two', 'second.mp4')])
        node.tick(True)
        health = read_health(self.home, 'test')
        self.assertEqual((health['active'], health['models']), (3, {'marker': 'busy'}))
        self.assertNotIn('models', read_health(self.home, 'other'))
        child.send('ready')
        node.finish_dead = Mock(return_value=True)
        node.tick(True)
        node.finish_dead.assert_called_once_with('one')
        self.assertEqual(slot.state, 'ready')
        self.assertEqual(set(node.jobs), {'live', 'two'})
