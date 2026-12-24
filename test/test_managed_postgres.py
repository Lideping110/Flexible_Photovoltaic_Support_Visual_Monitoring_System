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

    def test_shared_parameters_and_task_filter_after_restart(self):
        config = Path(__file__).resolve().parents[1] / 'config.yaml'
        r = RouteService(config, self.path.parent, require_postgres=True)
        cat = r.catalogue()
        cat['parameters']['pole_confidence'] = 0.634
        saved = r.dispatch('save-parameters', cat)
        self.assertEqual(saved['revision'], 1)
        r = RouteService(config, self.path.parent, require_postgres=True)
        cat = r.catalogue()
        self.assertFalse(cat['pending'])
        pole = next(row for row in cat['routes'] if row['config']['task']=='pole')
        self.assertEqual(pole['config']['confidence'], 0.634)
        with self.assertRaisesRegex(ValueError, '不匹配'):
            r.dispatch('start', dict(id=pole['config']['id'],version=pole['version'],task='marker',request='wrong'))
        self.assertEqual(r._status()['runs'], [])
        self.assertIn(pole['config']['id'], r.display_names()[0])

    def test_saved_analysis_plans_after_restart(self):
        config = Path(__file__).resolve().parents[1] / 'config.yaml'
        r = RouteService(config, self.path.parent, require_postgres=True)
        cfg = dict(r.template(), id='testplan', task='marker', name='北区', url='clip.mp4')
        cfg = r.with_parameters(cfg,r.catalogue()['parameters'])
        with connection(r.db) as db:
            db.execute("INSERT INTO routes VALUES('testplan',1,?,1)",(json.dumps(cfg),))
        plan = r.dispatch('save-task',dict(route='testplan',task='marker',name='检查',version=1))
        r = RouteService(config, self.path.parent, require_postgres=True)
        self.assertEqual(r.catalogue()['tasks'],[plan])
        self.assertEqual(r.latest(),{})
        key='a'*64
        with connection(r.db) as db:
            db.execute("INSERT INTO runs(id,route,task,baseline,version,status,started,ended) VALUES(?,'testplan','marker',?,1,'completed',1,2)",(self.rid,key))
            db.execute('INSERT INTO cleared_runs VALUES(?,0)', (self.rid,))
            for name, blob in [('init_state.json', b'{"targets":[]}'),('init_frame.jpg',b'frame')]:
                db.execute('INSERT INTO assets VALUES(?,?,?,?)',(key,name,blob,hashlib.sha256(blob).hexdigest()))
        self.assertEqual(r.saved_baselines('marker')[0]['name'],'北区')
        self.assertEqual(r.baseline_image(key,'init_frame.jpg'),b'frame')
        self.assertFalse(r.latest())
        r.dispatch('remove-task',plan)
        self.assertFalse(r.catalogue()['tasks'])

    def test_only_completed_manual_generation_becomes_active_after_restart(self):
        from route_service import finish_run
        config = Path(__file__).resolve().parents[1] / 'config.yaml'
        r = RouteService(config, self.path.parent, require_postgres=True)
        self.enterContext(patch.object(RouteService, 'launch'))
        self.enterContext(patch.object(RouteService, 'probe', return_value=dict(width=640,height=480,fps=25)))
        source = dict(r.catalogue()['template'], id='pgpole', name='PG测试', url='rtsp://mock/pole', device_id='cam1')
        r.publish(source,0)
        for i in (1,2):
            rid = r.start('pgpole',1,'manual'+str(i),True)['id']
            init = r.home / rid / 'output/pole/pgpole/init'
            init.mkdir(parents=True)
            target = dict(pid='P1',box=[0,0,50,100],baseline=dict(mode='image_relative',values=[10,0,11,100,i]))
            raw = json.dumps(dict(cam_id='pgpole',branch='pole',targets=[target])).encode()
            (init/'init_state.json').write_bytes(raw)
            (init/'init_frame.jpg').write_bytes(b'frame')
            with connection(r.db) as db:
                db.execute("INSERT INTO results(run,kind,ts,payload) VALUES(?,'measurement',1,'{}')",(rid,))
                finish_run(db,r.home/rid,'stopped',2)
        r = RouteService(config, self.path.parent, require_postgres=True)
        rid = r.start('pgpole',1,'restore')['id']
        self.assertEqual((r.home / rid / 'output/pole/pgpole/init/init_state.json').read_bytes(),raw)
        with connection(r.db) as db:
            self.assertEqual(tuple(db.execute('SELECT COUNT(*),SUM(active) FROM baseline_versions').fetchone()),(2,1))

    def test_overview_reads_only_selected_run_and_joint_windows(self):
        service = RouteService(Path(__file__).resolve().parents[1] / 'config.yaml', self.path.parent, require_postgres=True)
        with connection(self.path) as db:
            for route,task in [('pole_cam_01','pole'),('marker_cam_01','marker')]:
                db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES(?,?,1,?,'running',1)",
                           (task,route,task))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES('pole','measurement',1,?)",
                       (json.dumps(dict(pid='P1',delta_lr_deg=3,status='OK')),))
            db.execute("INSERT INTO results(run,kind,ts,payload) VALUES('marker','spectrum',30,?)",
                       (json.dumps(dict(axis='joint',pid='S1',low_pid='M1',high_pid='M2',valid=True,
                                        f1_hz=2.4,offsets_mm=[3,-1],static_valid_sides=[True,True])),))
        rows = {item['task']: item for item in service.dispatch('overview-trends',{})['runs']}
        self.assertEqual(rows['pole']['series']['lr'][0]['points'],[(1,3)])
        self.assertEqual(rows['marker']['series']['frequency'][0]['points'],[(30,2.4)])
        self.assertEqual(rows['marker']['series']['sag'][1]['points'],[(30,-1)])
        self.assertNotIn('series',service.dispatch('overview-trends',{'known':{k:v['cursor'] for k,v in rows.items()}})['runs'][0])

    def test_managed_alarm_time_and_severity(self):
        config = Path(__file__).resolve().parents[1] / 'config.yaml'
        service = RouteService(config, self.path.parent, require_postgres=True)
        with connection(self.path) as db:
            db.execute("INSERT INTO routes VALUES('demo',1,?,1)", (json.dumps(dict(name='东侧相机',url='@configured')),))
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES(?,'demo',1,'pole','running',1)", (self.rid,))
        store = ResultStore(self.output, self.rid)
        self.addCleanup(store.db.close)
        store.add(dict(kind='measurement', cam_id='demo', ts=3.0,
                       data=dict(pid='P1', frame_id=3, delta_lr_deg=-4, status='OK')))
        with patch('utils.dingtalk_notify.current',return_value=None):
            record, = service.records()
        self.assertEqual(record['severity'], '严重')
        self.assertEqual(record['source_name'], '东侧相机')
        self.assertTrue(record['alarm_time'])
        self.assertFalse(record['can_notify'])  # No candidate image.
        self.assertEqual(service.dispatch('alarm-action',dict(action='ack',id=record['id'],run=self.rid)), {'status':'ack'})

    def test_archive_survives_sqlite_cutover(self):
        config = Path(__file__).resolve().parents[1] / 'config.yaml'
        with sqlite3.connect(self.path) as raw:
            raw.executescript(SCHEMA)
            raw.execute("INSERT INTO routes VALUES('marker_cam_02',1,'{}',1)")
            raw.execute("INSERT INTO archived_routes VALUES('marker_cam_02',2)")
        raw.close()
        self.assertEqual(migrate(self.path)['archived_routes'], 1)
        routes = RouteService(config, self.path.parent, require_postgres=True)
        names = {row['config']['id'] for row in routes.catalogue()['routes']}
        self.assertNotIn('marker_cam_02', names)
        self.assertIn('pole_cam_01', names)
        with self.assertRaisesRegex(ValueError, '已移除'):
            routes.start('marker_cam_02', 1, 'request')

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

    def test_worker_only_consumes_committed_local_commands(self):
        from utils import node_dispatch as node
        svc = RouteService('config.yaml', self.path.parent)
        dispatch = node.Dispatcher(svc, node.LOCAL_NODE, not_before=0)
        with patch.object(svc, 'launch') as launch, patch.object(svc, 'source', return_value='input.mp4'):
            with connection(self.path) as db:
                db.execute("INSERT INTO routes VALUES('cam',1,'{}',1)")
                db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?, 'cam',1,'starting',1)", (self.rid,))
                node.enqueue(db, node.LOCAL_NODE, self.rid, 1, 'start')
                dispatch.poll()
                launch.assert_not_called()
            dispatch.poll(expire_only=True)
            launch.assert_not_called()
            dispatch.poll()
            dispatch.poll()
            launch.assert_called_once_with(self.rid, 'input.mp4')

    def test_split_no_replay_and_stop_is_scoped_to_one_route(self):
        import time
        from utils import node_dispatch as node
        svc = RouteService('config.yaml', self.path.parent)
        dest = svc.destination = node.LOCAL_NODE
        svc.split_node = True
        boot = time.time() - 1
        dispatch = node.Dispatcher(svc, dest, not_before=boot)
        routes = [self.rid, uuid.uuid4().hex, uuid.uuid4().hex]
        with connection(self.path) as db:
            for rid, started in zip(routes, (boot + 0.5, boot + 0.5, boot - 1)):
                db.execute("INSERT INTO routes VALUES(?,1,'{}',1)", (rid,))
                db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?,?,1,'starting',?)", (rid, rid, started))
                node.enqueue(db, dest, rid, 1, 'start')
        a, b, old = routes
        for rid in (b, old):
            (self.path.parent / rid).mkdir()
        with patch.object(svc, 'launch') as launch, patch.object(svc, 'source', return_value='input.mp4'):
            for ident, rid in dispatch.pending():
                phase = 'superseded' if rid == old else 'accepted'
                self.assertEqual(dispatch.process(ident, rid), phase)
                self.assertIsNone(dispatch.process(ident, rid))
            self.assertEqual(launch.call_count, 2)
        with connection(self.path) as db:
            db.execute("UPDATE runs SET status='running',pid=1 WHERE id IN (?,?)", (a,b))
        svc.stop(a)
        self.assertFalse((self.path.parent/a/'STOP').exists())
        # A stop that expires while the worker is down is retryable.
        command, = dispatch.pending()
        with patch('utils.node_dispatch.time.time', return_value=time.time() + 100):
            dispatch.poll(expire_only=True)
        self.assertEqual({r['id']: r['status'] for r in svc.status()['runs']}, {a:'running', b:'running', old:'failed'})
        svc.stop(a)
        retry, = dispatch.pending()
        self.assertNotEqual(command[0], retry[0])
        self.assertIsNone(dispatch.process(*command))
        self.assertEqual(dispatch.process(*retry), 'accepted')
        self.assertTrue((self.path.parent/a/'STOP').exists())
        self.assertFalse((self.path.parent/b/'STOP').exists())
        self.assertEqual({r['id']: r['status'] for r in svc.status()['runs']}, {a:'stopping', b:'running', old:'failed'})

    def test_split_child_cannot_claim_until_queue_acceptance_commits(self):
        from unittest.mock import Mock
        from route_service import managed_run
        from utils import node_dispatch as node
        RouteService('config.yaml', self.path.parent)
        dest = node.LOCAL_NODE
        with connection(self.path) as db:
            db.execute("INSERT INTO runs(id,route,version,task,status,started) VALUES(?,'cam',1,'pole','starting',1)", (self.rid,))
            node.enqueue(db, dest, self.rid, 1, 'start')
        run = Mock()
        with patch.dict(os.environ, PV_MANAGED_NODE_TARGET=dest):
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
        dest = node.LOCAL_NODE
        dispatch = node.Dispatcher(svc, dest)
        with connection(self.path) as db:
            db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?, 'cam',1,'starting',1)", (self.rid,))
            node.enqueue(db, dest, self.rid, 1, 'start')
            db.execute("UPDATE node_commands SET phase='accepted',expires=1 WHERE run=?", (self.rid,))
        dispatch.expire_unclaimed()
        self.assertEqual(svc.status()['runs'][0]['status'], 'failed')

    def test_expired_command_and_cancel_before_delivery(self):
        from utils import node_dispatch as node
        svc = RouteService('config.yaml', self.path.parent)
        dest = svc.destination = node.LOCAL_NODE
        dispatch = node.Dispatcher(svc, dest)
        cancelled = uuid.uuid4().hex
        with connection(self.path) as db:
            for rid in (cancelled, self.rid):
                db.execute("INSERT INTO runs(id,route,version,status,started) VALUES(?,?,1,'starting',1)", (rid, rid))
                node.enqueue(db, dest, rid, 1, 'start')
        svc.stop(cancelled)
        with patch('utils.node_dispatch.time.time', return_value=9999999999):
            dispatch.poll(expire_only=True)
        self.assertEqual({r['id']:r['status'] for r in svc.status()['runs']}, {cancelled:'stopped',self.rid:'failed'})
