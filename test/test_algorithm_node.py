"""Control-loop tests without camera streams or a live database."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from utils.algorithm_node import AlgorithmNode, read_health


class ResidentNodeTests(unittest.TestCase):
    def test_idle_heartbeat_and_child_failure_isolation(self):
        with TemporaryDirectory() as path:
            home = Path(path)
            service = SimpleNamespace(home=home, destination='pv/test/worker', launch=Mock())
            node = AlgorithmNode(service, threading.Event())
            node.reconcile_old = Mock()
            node.dispatch.expire_unclaimed = Mock()
            node.tick(True)
            self.assertEqual(read_health(home, service.destination), dict(present=True, online=True, active=0))
            self.assertFalse(read_health(home, 'pv/test/other')['online'])
            service.launch.assert_not_called()
            a, b = Mock(), Mock()
            a.poll.return_value, b.poll.return_value = 1, None
            slot = node.models['marker'] = Mock(state='busy')
            slot.submit.side_effect = [a, b]
            node.launch('route-a', 'a.mp4', 'marker')
            node.launch('route-a', 'a.mp4', 'marker')
            node.launch('route-b', 'b.mp4', 'marker')
            self.assertEqual(slot.submit.call_count, 2)
            service.launch.assert_not_called()
            node.finish_dead = Mock(return_value=True)
            node.next_heartbeat = 0
            node.tick(True)
            self.assertEqual(read_health(home, service.destination)['active'], 1)
            node.finish_dead.assert_called_once_with('route-a')
            self.assertEqual(node.jobs, {'route-b': b})
            b.terminate.assert_not_called()
            node.next_heartbeat = 0
            node.tick(False)
            self.assertFalse(read_health(home, service.destination)['online'])

    def test_database_failure_leaves_node_waiting_and_reconnects(self):
        with TemporaryDirectory() as path:
            service = SimpleNamespace(home=Path(path), destination='local-postgres')
            node = AlgorithmNode(service, threading.Event())
            node.dispatch.poll = Mock(side_effect=[RuntimeError('offline'), None])
            node.stop.wait = Mock(side_effect=lambda timeout: node.stop.set() if timeout == 1 else False)
            node.tick = Mock()
            node.serve()
            self.assertEqual([c.args for c in node.tick.call_args_list], [(False,), (True,)])
