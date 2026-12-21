"""Single-station MQTT control. Only committed local run intents can launch a job."""
import json
from contextlib import closing
import re
import ssl
import threading
import time
import uuid

from .managed_db import connection

SCHEMA = '''
CREATE TABLE IF NOT EXISTS node_commands(
    command_id TEXT PRIMARY KEY, run TEXT NOT NULL REFERENCES runs(id),
    target TEXT NOT NULL, action TEXT NOT NULL, message TEXT NOT NULL,
    expires REAL NOT NULL, phase TEXT NOT NULL, UNIQUE(run,action)
);
CREATE TABLE IF NOT EXISTS node_receipts(
    command_id TEXT PRIMARY KEY REFERENCES node_commands(command_id), published REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS command_delivery ON node_commands(target,phase,expires);
'''


def target(site, node):
    if not all(re.fullmatch(r'[A-Za-z0-9_-]{1,48}', x) for x in (site, node)):
        raise ValueError('invalid MQTT destination')
    return f'pv/{site}/{node}'


def enqueue(db, destination, run, version, action, *, split=False):
    if not re.fullmatch('[0-9a-f]{32}', run) or action not in ('start', 'stop'):
        raise ValueError('invalid command')
    ident = uuid.uuid4().hex
    expires = int(time.time()) + 90
    body = json.dumps(dict(schema=1, command_id=ident, run_id=run, action=action,
                           config_version=version, expires=expires,
                           **({"type": {"start": "StartTask", "stop": "StopTask"}[action]} if split else {})), separators=(',', ':'))
    if split and action == 'stop':
        # Reissue an expired stop with a fresh ID, never replay its old payload.
        db.execute("DELETE FROM node_receipts WHERE command_id IN (SELECT command_id FROM node_commands WHERE run=? AND action='stop' AND phase='expired')", (run,))
        db.execute("DELETE FROM node_commands WHERE run=? AND action='stop' AND phase='expired'", (run,))
    db.execute('''INSERT INTO node_commands VALUES(?,?,?,?,?,?, 'pending')
                  ON CONFLICT(run,action) DO NOTHING''', (ident, run, destination, action, body, expires))


class Dispatcher:
    def __init__(self, service, destination, *, not_before=None, launch=None):
        self.service = service
        self.destination = destination
        self.not_before = not_before
        self.launch = launch

    def connect(self):
        return connection(self.service.db, require_postgres=True)

    def pending(self):
        with self.connect() as db:
            rows = db.execute('''SELECT * FROM node_commands WHERE target=? AND phase='pending'
                                 ORDER BY expires LIMIT 100''', (self.destination,)).fetchall()
        messages = []
        for row in rows:
            if row['expires'] > time.time():
                messages.append(row['message'])
                continue
            with self.connect() as db:
                db.lock_write('claim:' + row['run'])
                changed = db.execute("UPDATE node_commands SET phase='expired' WHERE command_id=? AND phase='pending'",
                                     (row['command_id'],)).rowcount
                if changed and row['action'] == 'start':
                    db.execute("""UPDATE runs SET status='failed',ended=?,note='节点启动命令超时'
                                  WHERE id=? AND status='starting' AND pid IS NULL""", (time.time(), row['run']))
                if changed and row['action'] == 'stop' and getattr(self.service, 'split_node', False):
                    db.execute("""UPDATE runs SET status=CASE WHEN pid IS NULL THEN 'starting' ELSE 'running' END
                                  WHERE id=? AND status='stopping'""", (row['run'],))
        return messages

    def accept(self, topic, raw, retained=False):
        if retained or topic != self.destination + '/cmd' or len(raw) > 1024:
            return None
        # Match the exact bytes we serialized, not arbitrary instructions from a broker.
        try:
            body = raw.decode('ascii')
            ident = json.loads(body)['command_id']
        except (ValueError, TypeError, KeyError):
            return None
        if not isinstance(ident, str) or not re.fullmatch('[a-f0-9]{32}', ident):
            return None
        with self.connect() as db:
            row = db.execute('SELECT * FROM node_commands WHERE command_id=? AND target=? AND message=?',
                             (ident, self.destination, body)).fetchone()
            if not row:
                return None
            rid = row['run']
            db.lock_write('claim:' + rid)
            current = db.execute('SELECT phase FROM node_commands WHERE command_id=?', (ident,)).fetchone()
            if not current:
                return None
            phase = current[0]
            if phase == 'pending':
                if row['expires'] <= time.time():
                    return None
                run = db.execute('SELECT * FROM runs WHERE id=?', (rid,)).fetchone()
                if row['action'] == 'start' and run['status'] == 'starting' and not run['pid']:
                    if self.not_before is not None and run['started'] < self.not_before:
                        db.execute("UPDATE runs SET status='failed',ended=?,note='算法服务已重启，请重新提交任务' WHERE id=?", (time.time(), rid))
                        phase = 'superseded'
                    else:
                        phase = self._start(db, rid, run)
                elif row['action'] == 'stop' and run['ended'] is None:
                    (self.service.home / rid / 'STOP').touch()
                    phase = 'accepted'
                else:
                    phase = 'superseded'
                db.execute('UPDATE node_commands SET phase=? WHERE command_id=?', (phase, ident))
            return json.dumps(dict(command_id=ident, run_id=rid, phase=phase))

    def _start(self, db, rid, run):
        try:
            cfg = db.execute('SELECT config FROM routes WHERE id=? AND version=?',
                                     (run['route'], run['version'])).fetchone()[0]
            source = self.service.source(json.loads(cfg))
            (self.launch or self.service.launch)(rid, source)
            return 'accepted'
        except (OSError, ValueError) as exc:
            if self.not_before is None:
                raise
            db.execute("UPDATE runs SET status='failed',ended=?,note=? WHERE id=?",
                       (time.time(), '算法任务启动失败（' + type(exc).__name__ + '）', rid))
            return 'failed'

    def result_notices(self):
        from .upload_queue import FILE, open_queue
        with self.connect() as db:
            runs = db.execute("""SELECT c.run FROM node_commands c JOIN runs r ON r.id=c.run
                WHERE c.target=? AND c.action='start' AND c.phase IN ('accepted','started')
                AND r.ended IS NULL""", (self.destination,)).fetchall()
        for (rid,) in runs:
            folder = self.service.home / rid
            if not (folder / 'mqtt-results').is_file() or not (folder / FILE).is_file():
                continue
            with closing(open_queue(folder)) as q:
                batch = q.execute('SELECT seq,amount FROM queue ORDER BY seq LIMIT 32').fetchall()
                if batch:
                    stream = q.execute('SELECT stream FROM origin WHERE id=1').fetchone()[0]
                    yield json.dumps(dict(schema=1, run_id=rid, stream=stream, through=batch[-1][0],
                                          count=sum(n for _, n in batch)), separators=(',', ':'))

    def consume_notice(self, topic, raw, retained=False):
        # The broker can signal a batch, never supply executable paths or replace its content.
        from .upload_queue import FILE, deliver, open_queue
        from .result_store import ResultStore
        if retained or topic != self.destination + '/results' or len(raw) > 512:
            return None
        notice = json.loads(raw)
        rid, stream, end = notice['run_id'], notice['stream'], notice['through']
        if (notice.get('schema') != 1 or type(end) is not int or not 0 < end < 2**63
                or not all(isinstance(k, str) and re.fullmatch('[0-9a-f]{32}', k) for k in (rid, stream))):
            return None
        with self.connect() as db:
            if not db.execute("""SELECT 1 FROM node_commands WHERE run=? AND target=? AND action='start'
                              AND phase IN ('accepted','started','failed')""", (rid, self.destination)).fetchone():
                return None
        folder = self.service.home / rid
        if not (folder / 'mqtt-results').is_file() or not (folder / FILE).is_file():
            return None
        store = ResultStore(folder / 'output', rid, upload=True)
        with closing(store.db), closing(open_queue(folder)) as q:
            deliver(store, q, through=end, origin=stream)
            cursor = store.db.execute('SELECT last_seq FROM upload_cursor WHERE run=? AND stream=?',
                                      (rid, stream)).fetchone()
            if cursor and cursor[0] >= end:
                return json.dumps(dict(run_id=rid, stream=stream, through=end, phase='committed'))
        return None

    def outcomes(self):
        with self.connect() as db:
            # Allow at least two minutes after acceptance for the worker to claim its PID.
            db.execute("""UPDATE runs SET status='failed',ended=?,note='节点未在期限内登记进程'
                WHERE pid IS NULL AND ended IS NULL AND status IN ('starting','stopping')
                AND id IN (SELECT run FROM node_commands WHERE target=? AND action='start'
                    AND phase='accepted' AND expires<?)""", (time.time(), self.destination, time.time()-120))
            rows = db.execute("""SELECT c.command_id,c.action,r.status,r.pid,r.ended FROM node_commands c
                JOIN runs r ON c.run=r.id WHERE c.target=? AND c.phase='accepted'""", (self.destination,)).fetchall()
            for row in rows:
                if row['ended'] is None and not (row['action'] == 'start' and row['pid']):
                    continue
                phase = ('failed' if row['status'] == 'failed' else
                         ('started' if row['pid'] else 'superseded') if row['action'] == 'start' else
                         ('stopped' if row['status'] == 'stopped' else 'superseded'))
                db.execute("UPDATE node_commands SET phase=? WHERE command_id=? AND phase='accepted'",
                           (phase, row['command_id']))
            pending = db.execute("""SELECT c.command_id,c.run,c.phase FROM node_commands c
                LEFT JOIN node_receipts p ON p.command_id=c.command_id
                WHERE c.target=? AND c.phase NOT IN ('pending','accepted') AND p.command_id IS NULL
                ORDER BY c.expires,c.command_id LIMIT 100""", (self.destination,))
            return [json.dumps(dict(command_id=key, run_id=rid, phase=phase)) for key, rid, phase in pending]

    def confirm(self, ident):
        with self.connect() as db:
            db.execute("""INSERT INTO node_receipts SELECT command_id,? FROM node_commands
                WHERE command_id=? AND target=? AND phase NOT IN ('pending','accepted')
                ON CONFLICT(command_id) DO NOTHING""", (time.time(), ident, self.destination))


def publish_outcomes(dispatcher, client, inflight):
    # Broker PUBACK, not publish() returning, makes the receipt durable. Restart can duplicate it.
    for ident, info in list(inflight.items()):
        if info.is_published():
            dispatcher.confirm(ident)
            del inflight[ident]
    for body in dispatcher.outcomes():
        ident = json.loads(body)['command_id']
        if ident not in inflight and client.is_connected():
            info = client.publish(dispatcher.destination + '/ack', body, qos=1, retain=False)
            if info.rc == 0:
                inflight[ident] = info


def client_for(dispatcher, settings, role="combined"):
    import paho.mqtt.client as mqtt
    prefix = dispatcher.destination
    profile = settings.get(role, settings)
    context = ssl.create_default_context(cafile=profile['ca'])
    context.load_cert_chain(profile['cert'], profile['key'])
    suffix = '' if role == 'combined' else '-' + role
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=prefix.replace('/', '-') + suffix)
    client.tls_set_context(context)
    client.max_queued_messages_set(200)

    ready = client.control_ready = threading.Event()
    cmd_mid = None

    def connected(client, userdata, flags, reason_code, properties):
        nonlocal cmd_mid
        ready.clear()
        cmd_mid = None
        if not reason_code.is_failure:
            if role == 'dashboard':
                ready.set()
            else:
                rc, mid = client.subscribe(prefix + '/cmd', qos=1)
                if rc == mqtt.MQTT_ERR_SUCCESS:
                    cmd_mid = mid
            if role != 'worker' and dispatcher.service.mqtt_results:
                client.subscribe(prefix + '/results', qos=1)

    def subscribed(client, userdata, mid, reason_codes, properties):
        if mid == cmd_mid:
            if reason_codes and not any(code.is_failure for code in reason_codes):
                ready.set()
            else:
                print('MQTT /cmd subscription denied; check Broker ACL', flush=True)

    def disconnected(client, userdata, disconnect_flags, reason_code, properties):
        ready.clear()

    def received(client, userdata, msg):
        try:
            if dispatcher.service.mqtt_results and msg.topic == prefix + '/results':
                ack = dispatcher.consume_notice(msg.topic, msg.payload, msg.retain)
            elif role != 'dashboard':
                ack = dispatcher.accept(msg.topic, msg.payload, msg.retain)
            else:
                ack = None
            if ack:
                client.publish(prefix + '/ack', ack, qos=1, retain=False)
        except Exception as exc:
            print('MQTT command unavailable:', type(exc).__name__, flush=True)

    client.on_connect = connected
    client.on_disconnect = disconnected
    client.on_subscribe = subscribed
    client.on_message = received
    client.connect_async(settings['host'], int(settings.get('port', 8883)), keepalive=30)
    return client


def serve(dispatcher, client, stop, role="combined", tick=None):
    prefix = dispatcher.destination
    client.loop_start()
    try:
        inflight = {}
        next_control = 0
        while not stop.wait(0.5):
            try:
                if tick is not None:
                    tick(client.is_connected() and client.control_ready.is_set())
                if role != 'dashboard' and dispatcher.service.mqtt_results and client.is_connected():
                    for body in dispatcher.result_notices():
                        client.publish(prefix + '/results', body, qos=1, retain=False)
                if time.monotonic() < next_control:
                    continue
                next_control = time.monotonic() + 3
                if role != 'worker':
                    messages = dispatcher.pending()  # Expire even when disconnected.
                    if client.is_connected():
                        for body in messages:
                            client.publish(prefix + '/cmd', body, qos=1, retain=False)
                if role != 'dashboard':
                    publish_outcomes(dispatcher, client, inflight)
            except Exception as exc:
                print('MQTT dispatch unavailable:', type(exc).__name__, flush=True)
    finally:
        client.disconnect()
        client.loop_stop()
