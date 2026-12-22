"""Model lifetime, per-job isolation and dispatch, without a GPU or a database."""
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import threading
import time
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

    def test_completion_is_per_run_and_crash_retires_only_active_jobs(self):
        slot, child = self.slot()
        first = slot.submit('a', 'a.mp4')
        second = slot.submit('b', 'rtsp://test/camera')
        self.assertEqual(child.recv(), ('a', 'a.mp4'))
        self.assertEqual(child.recv(), ('b', 'rtsp://test/camera'))
        self.assertEqual(second.pid, first.pid)
        child.send(('done', 'a', 1))
        self.assertEqual(first.poll(), 1)
        self.assertIsNone(second.poll())
        third = slot.submit('c', 'c.mp4')
        child.send(('done', 'b', 0))
        self.assertEqual(second.poll(), 0)
        slot.process.is_alive.return_value = False
        self.assertEqual(third.poll(), 1)
        self.assertEqual(second.poll(), 0)
        self.assertIsNone(slot.submit('d', 'd.mp4'))
        self.assertEqual(slot.state, 'error')
        with patch('utils.resident.mp.get_context') as context:
            slot.maintain()
            context.assert_not_called()
            slot.retry = 0
            context.return_value.Pipe.return_value = (Mock(), Mock())
            slot.maintain()
            context.return_value.Process.return_value.start.assert_called_once()
            self.assertEqual(slot.state, 'loading')

    def test_queued_cold_jobs_are_bounded_and_initial_warmup_has_deadline(self):
        slot, child = self.slot()
        slot.refresh()
        slot.state = 'loading'
        slot.started = time.monotonic()
        slot.capacity = 1
        job = slot.submit('a', 'file.mp4')
        self.assertEqual(slot.state, 'loading')
        self.assertIsNone(slot.submit('b', 'file.mp4'))
        with patch('utils.resident.time.monotonic', return_value=181):
            slot.started = 0
            self.assertIsNone(job.poll())
        slot.process.terminate.assert_called_once()

    def test_live_and_concurrent_files_share_one_branch(self):
        slot, child = self.slot()
        node = AlgorithmNode(self.service, threading.Event())
        node.models['marker'] = slot
        node.reconcile_old = Mock()
        node.dispatch.expire_unclaimed = Mock()
        for rid, source in [('live', 'rtsp://camera'), ('one', 'first.mp4'), ('two', 'second.mp4')]:
            node.launch(rid, source, 'marker')
            node.launch(rid, source, 'marker')
            self.assertEqual(child.recv(), (rid, source))
        self.assertFalse(child.poll())
        self.service.launch.assert_not_called()
        node.tick(True)
        health = read_health(self.home, 'test')
        self.assertEqual((health['active'], health['models']), (3, {'marker': 'busy'}))
        child.send(('done', 'one', 0))
        node.finish_dead = Mock(return_value=True)
        node.tick(True)
        node.finish_dead.assert_called_once_with('one')
        self.assertEqual(slot.state, 'busy')
        self.assertEqual(set(node.jobs), {'live', 'two'})
