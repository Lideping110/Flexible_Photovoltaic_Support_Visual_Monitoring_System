"""Equivalence and delivery checks for offline analysis, without loading YOLO."""
import os
import queue
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pole_tilt_monitor.vision import local_centerline_points
from utils.capture import _service_file_qos, run_file_inference
from utils.common import SENTINEL


class FileAnalysisTests(unittest.TestCase):
    def test_file_qos_only_requests_execution_speed_in_service_session(self):
        import ctypes as ct
        kernel = Mock()

        def session(pid, out):
            self.assertEqual(pid, os.getpid())
            ct.cast(out, ct.POINTER(ct.c_uint32))[0] = session_id
            return True

        kernel.ProcessIdToSessionId.side_effect = session
        session_id = 1
        _service_file_qos(kernel)
        kernel.SetProcessInformation.assert_not_called()
        session_id = 0
        with patch('utils.capture.log'):
            _service_file_qos(kernel)
        kernel.SetProcessInformation.assert_called_once()
        handle, info, state, size = kernel.SetProcessInformation.call_args.args
        self.assertEqual(handle.value, ct.c_void_p(-1).value)
        self.assertEqual((info, list(state), size), (4, [1, 1, 0], 12))

    @unittest.skipUnless(os.name == 'nt', 'Windows service scheduling')
    def test_unavailable_file_qos_does_not_interrupt_inference(self):
        cap = Mock()
        cap.get.return_value = 20
        cap.grab.side_effect = [True, False]
        cap.retrieve.return_value = True, np.zeros((10, 10, 3), np.uint8)
        with patch('utils.capture._service_file_qos', side_effect=OSError('unavailable')):
            self.assertEqual(self.run_file('marker', cap), [(0, 0)])

    def test_centerline_matches_interpolated_percentile_and_in_place_median(self):
        rng = np.random.default_rng(539)
        mask = np.zeros((125, 200), dtype=bool)
        for i in range(len(mask)):
            mask[i, rng.choice(mask.shape[1], i, replace=False)] = True
        rng.shuffle(mask)
        for window in (2, 5, 10):
            rows = []
            for y, row in enumerate(mask):
                xs = np.flatnonzero(row)
                if len(xs) < 2:
                    continue
                lo, hi = np.percentile(xs, [5, 95])
                inside = xs[(xs >= lo) & (xs <= hi)]
                if not len(inside):
                    inside = xs
                rows.append([(inside.min() + inside.max()) / 2., y])
            expected = np.array(rows)
            k = window // 2
            for i in range(len(expected)):
                expected[i, 0] = np.median(expected[max(0, i-k):i+k+1, 0])
            np.testing.assert_array_equal(local_centerline_points(mask, window=window), expected)
        for empty in (np.zeros((3, 8)), np.eye(8)):
            self.assertEqual(local_centerline_points(empty).shape, (0, 2))

    def run_file(self, branch, cap, stopped=False):
        cam = dict(id='test', task=branch, url='sample.mp4', undistort=False)
        cfg = dict(runtime=dict(output_dir='unused', queue={branch + '_frame': 1}, capture={}),
                   pole=dict(sample_fps=1))
        received = []
        stop = threading.Event()
        if stopped:
            stop.set()

        def worker(cfg, cameras, queues, result, *, ready_event, **kwargs):
            ready_event.set()
            while True:
                msg = queues['test'].get(timeout=3)
                if msg is SENTINEL:
                    break
                received.append((msg['frame_id'], msg['ts']))

        with patch.dict(os.environ), patch('utils.capture.open_camera', return_value=cap):
            run_file_inference(worker, cfg, cam, queue.Queue(), queue.Queue(), threading.Event(), stop, False)
        return received

    def test_bounded_queue_delivers_full_marker_sequence_and_sampled_poles(self):
        for branch, step in [('marker', 1), ('pole', 20)]:
            cap = Mock()
            cap.get.return_value = 20
            cap.grab.side_effect = [True]*43 + [False]
            cap.retrieve.return_value = True, np.zeros((10, 10, 3), np.uint8)
            self.assertEqual(self.run_file(branch, cap), [(f, f/20) for f in range(0, 43, step)])
            cap.release.assert_called_once()

    def test_failure_before_worker_ready_releases_the_waiting_decoder(self):
        cam = dict(id='test', task='marker', url='sample.mp4')
        cfg = dict(runtime=dict(output_dir='unused', queue={'marker_frame': 1}, capture={}))
        stop = threading.Event()
        worker = Mock(side_effect=RuntimeError('worker failed'))
        with patch('utils.capture._camera_loop'):
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                run_file_inference(worker, cfg, cam, queue.Queue(), queue.Queue(),
                                   threading.Event(), stop, False, engine=Mock())
            self.assertTrue(stop.is_set())
            self.assertTrue(worker.call_args.kwargs['ready_event'].is_set())
            self.assertFalse(any(t.name == 'route-decoder' for t in threading.enumerate()))

    def test_stop_and_decoder_exception_both_unblock_consumer(self):
        cap = Mock()
        self.assertEqual(self.run_file('marker', cap, stopped=True), [])
        cap.get.return_value = 20
        cap.grab.side_effect = RuntimeError('decoder failed')
        with self.assertRaisesRegex(RuntimeError, '视频文件解码失败'):
            self.run_file('marker', cap)
