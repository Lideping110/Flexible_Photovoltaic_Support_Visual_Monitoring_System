"""Optional live-server tests. PV_TEST_POSTGRES_DSN needs CREATEDB on a test cluster."""
import json
import hashlib
import os
import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import yaml

from route_service import SCHEMA, RouteService
from utils.managed_db import Database, connection
from utils.migrate_managed_postgres import migrate, preflight
from utils.result_store import ResultStore


class BackendSelectionTests(unittest.TestCase):
    def test_local_profile_fails_closed_and_is_scoped(self):
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ):
            os.environ.pop('PV_POSTGRES_DSN', None)
            path = Path(home) / 'monitoring.sqlite3'
            pending = path.parent / 'postgres.pending'
            pending.mkdir()
            with self.assertRaisesRegex(RuntimeError, '切换未完成'):
                Database(path)
            pending.rename(path.parent / 'postgres.active')
            with self.assertRaisesRegex(RuntimeError, '拒绝回退'):
                Database(path)
            self.assertFalse(path.exists())
            other = path.parent / 'other'
            other.mkdir()
            with connection(other / path.name) as db:
                self.assertFalse(db.postgres)

    @unittest.skipUnless(os.name == 'nt', 'Windows backup')
    def test_backup_excludes_cutover_profiles(self):
        from utils.windows_postgres import backup
        with tempfile.TemporaryDirectory() as root:
            home = Path(root) / 'monitoring'
            home.mkdir()
            path = home / 'monitoring.sqlite3'
            db = sqlite3.connect(path)
            db.executescript(SCHEMA)
            db.close()
            for marker in ('postgres.pending', 'postgres.active'):
                (home / marker).mkdir()
                (home / marker / 'connection.dpapi').write_bytes(b'test')
            (home / 'frame.jpg').write_bytes(b'frame')
            saved = backup(path)
            self.assertEqual((saved / 'frame.jpg').read_bytes(), b'frame')
            self.assertFalse(list(saved.glob('postgres.*')))

    def test_readonly_preflight(self):
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / 'source.db'
            raw = sqlite3.connect(path)
            try:
                raw.executescript(SCHEMA)
                raw.execute("INSERT INTO assets VALUES('k','frame',?,?)", (b'abc', hashlib.sha256(b'abc').hexdigest()))
                raw.commit()
                with patch('utils.migrate_managed_postgres.Database', side_effect=AssertionError):
                    self.assertEqual(preflight(path)['assets'], 1)
                raw.execute("UPDATE assets SET content=?", (b'bad',))
                raw.commit()
                with self.assertRaisesRegex(ValueError, '基准文件'):
                    preflight(path)
                raw.execute('DELETE FROM assets')
                raw.execute("INSERT INTO results VALUES(1,'missing','event',1,'{}')")
                raw.commit()
                with self.assertRaisesRegex(ValueError, '找不到运行'):
                    preflight(path)
            finally:
                raw.close()

    def test_explicit_empty_dsn_does_not_create_sqlite(self):
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, PV_POSTGRES_DSN=''):
            path = Path(home) / 'monitoring.sqlite3'
            with self.assertRaisesRegex(RuntimeError, '拒绝回退'):
                Database(path)
            self.assertFalse(path.exists())


@unittest.skipUnless(os.environ.get('PV_TEST_POSTGRES_DSN'), '需要专用 PostgreSQL 测试实例')
class PostgresTests(unittest.TestCase):
    def setUp(self):
        import psycopg
        from psycopg import sql
        from psycopg.conninfo import make_conninfo
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        home = Path(self.tmp.name)
        self.path = home / 'monitoring.sqlite3'
        self.rid = uuid.uuid4().hex
        self.output = home / self.rid / 'output'
        self.output.mkdir(parents=True)
        cfg = {'pole': {'alarm': {'left_right_deg': 2, 'front_back_deg': 0, 'total_deg': 0}}}
        (self.output.parent / 'config.yaml').write_text(yaml.safe_dump(cfg), 'utf8')
        dsn = os.environ['PV_TEST_POSTGRES_DSN']
        admin = psycopg.connect(dsn, autocommit=True)
        self.addCleanup(admin.close)
        database = 'pv_test_' + uuid.uuid4().hex
        name = sql.Identifier(database)
        admin.execute(sql.SQL('CREATE DATABASE {}').format(name))
        self.addCleanup(admin.execute, sql.SQL('DROP DATABASE {} WITH (FORCE)').format(name))
        self.enterContext(patch.dict(os.environ, PV_POSTGRES_DSN=make_conninfo(dsn, dbname=database)))

    def test_copy_restart_replay_snapshot_and_sequence(self):
        with sqlite3.connect(self.path) as raw:
            raw.executescript(SCHEMA)
            raw.execute("INSERT INTO routes VALUES('cam',1,'{}',1)")
            raw.execute("INSERT INTO runs(id,route,version,task,status,started,ended) VALUES(?, 'cam',1,'pole','completed',1,2)", (self.rid,))
            raw.execute("INSERT INTO results VALUES(41,?,'event',1,'{}')", (self.rid,))
        raw.close()
        self.assertEqual(migrate(self.path)['results'], 1)
        with self.assertRaisesRegex(ValueError, '不是空库'):
            migrate(self.path)
        store = ResultStore(self.output, self.rid)
        msg = dict(kind='measurement', cam_id='cam', ts=1., data=dict(pid='P1',frame_id=1,status='OK',delta_lr_deg=3.))
        try:
            with patch.object(store, 'replay', side_effect=RuntimeError('interrupted')):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    store.add(msg)
        finally:
            store.db.close()
        store = ResultStore(self.output, self.rid)
        try:
            self.assertEqual(store.replay(), 1)
            store.add(msg)
            store.snapshot({'ts': 1, 'poles': {'P1': msg['data']}})
        finally:
            store.close()
        svc = RouteService('config.yaml', self.path.parent)
        self.assertEqual(svc.status()['database'], 'postgresql')
        self.assertEqual(svc.latest()['cam']['snapshot']['ts'], 1)
        with connection(self.path) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT id,kind FROM results ORDER BY id')],
                             [(41, 'event'), (42,'measurement'), (43,'alarm')])
            event = json.loads(db.execute('SELECT payload FROM results WHERE id=43').fetchone()[0])
            self.assertEqual(event['evidence_reason'], 'candidate_missing')

        record = svc.records()[0]
        self.assertEqual(record['id'], 'run-43')
        svc.dispatch('alarm-action', dict(id=record['id'], run=self.rid, action='ack'))
        self.assertEqual(svc.records()[0]['actions']['ack']['actor'], 'admin')

    def test_queue_offline_commit_ack_loss_and_finish(self):
        from utils.upload_queue import BufferedStore, pending, recover, enqueue
        svc = RouteService('config.yaml', self.path.parent)
        with connection(self.path) as db:
            db.execute("INSERT INTO routes VALUES('cam',1,'{}',1)")
            db.execute("INSERT INTO runs(id,route,version,task,status,started,note) VALUES(?, 'cam',1,'pole','running',1,'test')", (self.rid,))
        folder = self.output.parent
        with patch.object(BufferedStore, '_upload', return_value=None):
            store = BufferedStore(self.output, self.rid)
            store.add(dict(kind='displacement', ts=0., data={'pid': 'M1'}))
            store.add(dict(kind='measurement', ts=1., cam_id='cam', data=dict(pid='P1', frame_id=1, delta_lr_deg=3.)))
            store.snapshot({'ts': 1})
            store.close()
        enqueue(folder, 'finish', ['completed', 2.0])
        with patch.dict(os.environ, PV_POSTGRES_DSN=''):
            self.assertFalse(recover(folder))
            self.assertFalse(svc.status()['online'])
        self.assertEqual(svc.status()['queued'], 4)
        with patch.object(ResultStore, 'replay', side_effect=RuntimeError('ack lost')):
            self.assertFalse(recover(folder))
        self.assertEqual(pending(folder), 4)
        self.assertTrue(recover(folder))
        self.assertTrue(recover(folder))
        self.assertEqual(pending(folder), 0)
        self.assertEqual(svc.status()['runs'][0]['counts'], {'displacement': 1, 'measurement': 1, 'alarm': 1})
        self.assertEqual(svc.status()['runs'][0]['status'], 'completed')
        self.assertEqual(svc.latest()['cam']['snapshot'], {'ts': 1})
        self.assertFalse(self.path.exists())

    def test_committed_mqtt_intents_only(self):
        from utils import node_dispatch as node
        svc = RouteService('config.yaml', self.path.parent)
        dest = svc.destination = node.target('test', 'worker')
        dispatch = node.Dispatcher(svc, dest)
        with connection(self.path) as db:
            db.execute("INSERT INTO routes VALUES('cam',1,'{}',1)")
            db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?, 'cam',1,'starting',1)", (self.rid,))
            node.enqueue(db, dest, self.rid, 1, 'start')
        raw = dispatch.pending()[0].encode()
        topic = dest + '/cmd'
        with patch.object(svc, 'launch') as launch, patch.object(svc, 'source', return_value='input.mp4'):
            self.assertIsNone(dispatch.accept(topic, raw, True))
            self.assertIsNone(dispatch.accept('wrong', raw))
            self.assertIsNone(dispatch.accept(topic, raw.replace(b'start', b'stop')))
            launch.assert_not_called()
            for _ in range(2):
                self.assertEqual(json.loads(dispatch.accept(topic, raw))['phase'], 'accepted')
            launch.assert_called_once_with(self.rid, 'input.mp4')
        self.assertEqual(dispatch.pending(), [])
        self.assertEqual(dispatch.outcomes(), [])
        with connection(self.path) as db:
            db.execute("UPDATE runs SET status='running',pid=1 WHERE id=?", (self.rid,))
        self.assertEqual(json.loads(dispatch.outcomes()[0])['phase'], 'started')
        from unittest.mock import Mock
        client = Mock()
        client.publish.return_value.rc = 0
        client.publish.return_value.is_published.return_value = False
        inflight = {}
        node.publish_outcomes(dispatch, client, inflight)
        node.publish_outcomes(dispatch, client, inflight)
        client.publish.assert_called_once()
        restarted = node.Dispatcher(svc, dest)
        self.assertEqual(len(restarted.outcomes()), 1)
        client.publish.return_value.is_published.return_value = True
        node.publish_outcomes(restarted, client, inflight)
        self.assertEqual(dispatch.outcomes(), [])
        svc.stop(self.rid)
        self.assertTrue((self.output.parent / 'STOP').exists())
        self.assertEqual(json.loads(dispatch.pending()[0])['action'], 'stop')

    def test_split_no_replay_and_stop_is_scoped_to_one_route(self):
        import time
        from utils import node_dispatch as node
        svc = RouteService('config.yaml', self.path.parent)
        dest = svc.destination = node.target('test', 'worker')
        svc.split_node = True
        boot = time.time() - 1
        dispatch = node.Dispatcher(svc, dest, not_before=boot)
        routes = [self.rid, uuid.uuid4().hex, uuid.uuid4().hex]
        with connection(self.path) as db:
            for rid, started in zip(routes, (boot + 0.5, boot + 0.5, boot - 1)):
                db.execute("INSERT INTO routes VALUES(?,1,'{}',1)", (rid,))
                db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?,?,1,'starting',?)", (rid, rid, started))
                node.enqueue(db, dest, rid, 1, 'start', split=True)
        a, b, old = routes
        for rid in (b, old):
            (self.path.parent / rid).mkdir()
        with patch.object(svc, 'launch') as launch, patch.object(svc, 'source', return_value='input.mp4'):
            for text in dispatch.pending():
                body = json.loads(text)
                self.assertEqual(body['type'], 'StartTask')
                phase = 'superseded' if body['run_id'] == old else 'accepted'
                self.assertEqual(json.loads(dispatch.accept(dest + '/cmd', text.encode()))['phase'], phase)
                self.assertEqual(json.loads(dispatch.accept(dest + '/cmd', text.encode()))['phase'], phase)
            self.assertEqual(launch.call_count, 2)
        with connection(self.path) as db:
            db.execute("UPDATE runs SET status='running',pid=1 WHERE id IN (?,?)", (a,b))
        svc.stop(a)
        self.assertFalse((self.path.parent/a/'STOP').exists())
        # A stop that expired while disconnected is explicitly retryable.
        raw = dispatch.pending()[0].encode()
        with patch('utils.node_dispatch.time.time', return_value=time.time() + 100):
            self.assertEqual(dispatch.pending(), [])
            self.assertEqual(json.loads(dispatch.accept(dest + '/cmd', raw))['phase'], 'expired')
        self.assertEqual({r['id']: r['status'] for r in svc.status()['runs']}, {a:'running', b:'running', old:'failed'})
        svc.stop(a)
        retry = dispatch.pending()[0].encode()
        self.assertNotEqual(json.loads(raw)['command_id'], json.loads(retry)['command_id'])
        self.assertEqual(json.loads(retry)['type'], 'StopTask')
        self.assertIsNone(dispatch.accept(dest + '/cmd', raw))
        self.assertEqual(json.loads(dispatch.accept(dest + '/cmd', retry))['phase'], 'accepted')
        self.assertTrue((self.path.parent/a/'STOP').exists())
        self.assertFalse((self.path.parent/b/'STOP').exists())
        self.assertEqual({r['id']: r['status'] for r in svc.status()['runs']}, {a:'stopping', b:'running', old:'failed'})

    def test_split_child_cannot_claim_until_mqtt_acceptance_commits(self):
        from unittest.mock import Mock
        from route_service import managed_run
        from utils import node_dispatch as node
        RouteService('config.yaml', self.path.parent)
        dest = node.target('test', 'worker')
        with connection(self.path) as db:
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES(?,'cam',1,'pole','starting',1)", (self.rid,))
            node.enqueue(db, dest, self.rid, 1, 'start', split=True)
        run = Mock()
        with patch.dict(os.environ, PV_MANAGED_MQTT_TARGET=dest):
            with self.assertRaisesRegex(ValueError, '启动指令未提交'):
                managed_run(self.output.parent / 'config.yaml', run)
            run.assert_not_called()
            with connection(self.path) as db:
                db.execute("UPDATE node_commands SET phase='accepted' WHERE run=?", (self.rid,))
            (self.output.parent / 'STOP').touch()
            self.assertEqual(managed_run(self.output.parent / 'config.yaml', run), 0)
            run.assert_not_called()
            with connection(self.path) as db:
                self.assertEqual(db.execute('SELECT status FROM runs WHERE id=?', (self.rid,)).fetchone()[0], 'stopped')

    def test_unclaimed_start_times_out(self):
        from utils import node_dispatch as node
        svc = RouteService('config.yaml', self.path.parent)
        dest = node.target('test', 'worker')
        dispatch = node.Dispatcher(svc, dest)
        with connection(self.path) as db:
            db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?, 'cam',1,'starting',1)", (self.rid,))
            node.enqueue(db, dest, self.rid, 1, 'start')
            db.execute("UPDATE node_commands SET phase='accepted',expires=1 WHERE run=?", (self.rid,))
        self.assertEqual(json.loads(dispatch.outcomes()[0])['phase'], 'failed')
        self.assertEqual(svc.status()['runs'][0]['status'], 'failed')

    def test_expired_command_and_cancel_before_delivery(self):
        from utils import node_dispatch as node
        svc = RouteService('config.yaml', self.path.parent)
        dest = svc.destination = node.target('test', 'worker')
        dispatch = node.Dispatcher(svc, dest)
        cancelled = uuid.uuid4().hex
        with connection(self.path) as db:
            for rid in (cancelled, self.rid):
                db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?,?,1,'starting',1)", (rid, rid))
                node.enqueue(db, dest, rid, 1, 'start')
        svc.stop(cancelled)
        with patch('utils.node_dispatch.time.time', return_value=9999999999):
            self.assertEqual(dispatch.pending(), [])
        self.assertEqual({r['id']:r['status'] for r in svc.status()['runs']}, {cancelled:'stopped',self.rid:'failed'})

    def test_mqtt_notice_cannot_inject_or_skip_batches(self):
        from utils import node_dispatch as node
        from utils.upload_queue import enqueue, pending
        svc = RouteService('config.yaml', self.path.parent)
        dest = node.target('test', 'worker')
        dispatch = node.Dispatcher(svc, dest)
        folder = self.output.parent
        (folder / 'mqtt-results').touch()
        with connection(self.path) as db:
            db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?, 'cam',1,'running',1)", (self.rid,))
            node.enqueue(db, dest, self.rid, 1, 'start')
            db.execute("UPDATE node_commands SET phase='accepted' WHERE run=?", (self.rid,))
        enqueue(folder, 'rows', [['displacement', 1., '{"pid":"A"}', None]])
        raw = next(dispatch.result_notices()).encode()
        self.assertNotIn(b'pid', raw)
        enqueue(folder, 'rows', [['displacement', 2., '{"pid":"A"}', None]])
        topic = dest + '/results'
        self.assertIsNone(dispatch.consume_notice(topic, raw, True))
        self.assertIsNone(dispatch.consume_notice('wrong', raw))
        bad = json.loads(raw)
        bad['stream'] = uuid.uuid4().hex
        self.assertIsNone(dispatch.consume_notice(topic, json.dumps(bad).encode()))
        self.assertEqual(pending(folder), 2)
        for _ in range(2):
            self.assertEqual(json.loads(dispatch.consume_notice(topic, raw))['phase'], 'committed')
        self.assertEqual(pending(folder), 1)
        self.assertEqual(svc.status()['runs'][0]['counts'], {'displacement': 1})
