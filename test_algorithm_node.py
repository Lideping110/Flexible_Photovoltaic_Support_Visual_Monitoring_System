"""Control-loop tests without camera streams or a production broker."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from utils.algorithm_node import AlgorithmNode, read_health
from utils.node_dispatch import client_for


class ResidentNodeTests(unittest.TestCase):
    def test_idle_heartbeat_and_child_failure_isolation(self):
        with TemporaryDirectory() as path:
            home = Path(path)
            service = SimpleNamespace(home=home, destination='pv/test/worker', launch=Mock())
            node = AlgorithmNode(service, threading.Event())
            node.reconcile_old = Mock()
            node.tick(True)
            self.assertEqual(read_health(home, service.destination), dict(present=True, online=True, active=0))
            self.assertFalse(read_health(home, 'pv/test/other')['online'])
            service.launch.assert_not_called()
            a, b = Mock(), Mock()
            a.poll.return_value, b.poll.return_value = 1, None
            service.launch.side_effect = [a, b]
            node.launch('route-a', 'a.mp4')
            node.launch('route-a', 'a.mp4')
            node.launch('route-b', 'b.mp4')
            self.assertEqual(service.launch.call_count, 2)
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

    def test_worker_ready_only_after_command_suback_dashboard_does_not_subscribe(self):
        import paho.mqtt.client as mqtt
        settings = dict(host='localhost', ca='ca.pem', cert='leaf.pem', key='key.pem')
        service = SimpleNamespace(mqtt_results=False)
        dispatch = SimpleNamespace(destination='pv/test/worker', service=service, accept=Mock(return_value=None))
        with patch('utils.node_dispatch.ssl.create_default_context'), patch.object(mqtt, 'Client') as factory:
            worker, dashboard = Mock(), Mock()
            factory.side_effect = [worker, dashboard]
            worker.subscribe.return_value = (mqtt.MQTT_ERR_SUCCESS, 4)
            accepted = SimpleNamespace(is_failure=False)
            rejected = SimpleNamespace(is_failure=True)
            client_for(dispatch, settings, 'worker')
            client_for(dispatch, settings, 'dashboard')
            self.assertNotEqual(factory.call_args_list[0].kwargs['client_id'], factory.call_args_list[1].kwargs['client_id'])
            worker.on_connect(worker, None, None, accepted, None)
            worker.subscribe.assert_called_once_with('pv/test/worker/cmd', qos=1)
            self.assertFalse(worker.control_ready.is_set())
            worker.on_subscribe(worker, None, 4, [rejected], None)
            self.assertFalse(worker.control_ready.is_set())
            worker.on_subscribe(worker, None, 4, [accepted], None)
            self.assertTrue(worker.control_ready.is_set())
            worker.on_disconnect(worker, None, None, rejected, None)
            self.assertFalse(worker.control_ready.is_set())
            dashboard.on_connect(dashboard, None, None, accepted, None)
            self.assertTrue(dashboard.control_ready.is_set())
            dashboard.subscribe.assert_not_called()
            message = SimpleNamespace(topic='pv/test/worker/cmd', payload=b'{}', retain=False)
            dashboard.on_message(dashboard, None, message)
            dispatch.accept.assert_not_called()
            worker.on_message(worker, None, message)
            dispatch.accept.assert_called_once_with(message.topic, message.payload, False)
