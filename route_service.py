"""Local single-station route catalogue. Only trusted server paths enter an analysis job."""
import base64
import copy
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import yaml

import threading
import media_gateway
import camera_manager

from utils.cable_force import load_force_config
from utils.config import _merge_defaults, _validate_cameras, camera_undistort
from utils.managed_db import connection
from utils.run_history import RunHistory
from utils.run_selection import source_url, visible_runs, alarm_run_join
from utils.overview_trends import OverviewTrends
from utils import live_baseline as lb
from utils import node_dispatch, alarm_actions, dingtalk_notify

ROOT = Path(__file__).resolve().parent
ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}')
ACTIVE = ('starting', 'running', 'stopping')
SHARED = ('pole', 'marker', 'static', 'force_enabled', 'spans', 'construction_temperature_c',
          'construction_note', 'use_construction')


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _baseline_fields(d, identity, info):
    fields = [d['id'], identity, d['view'], d['task'], info['width'], info['height'], d['undistort']]
    if d['task'] == 'pole':
        fields.extend([d['calibration'], d['pole']['measurement'], d['pole']['baseline']])
    else:
        fields.extend([d['marker']['calibration'], d['marker']['localization'], d['spans'], d['static'],
                       d['construction_temperature_c'] if d['use_construction'] else None])
    return fields


def _baseline_signature(fields):
    # JavaScript serializes 3.0 as 3. Normalize only integral floats, never bools or strings.
    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalize(v) for v in value]
        return int(value) if isinstance(value, float) and value.is_integer() else value
    return hashlib.sha256(('v2:' + dump(normalize(fields))).encode()).hexdigest()


def _matching_baseline(db, d, identity, info, signature):
    def lookup(key):
        head = db.execute('SELECT baseline FROM baseline_versions WHERE signature=? AND active=1', (key,)).fetchone()
        if head:
            return head[0]
        # Pre-versioning installations stored assets under the signature itself.
        if db.execute('SELECT 1 FROM assets WHERE baseline=? LIMIT 1', (key,)).fetchone():
            return key

    current = lookup(signature)
    if current:
        return current
    # Older keys used the original JSON spelling. Rebuild them with the CURRENT
    # file digest/device and probed resolution, only for equivalent configurations.
    seen = set()
    for row in db.execute('SELECT config FROM routes WHERE id=? ORDER BY version DESC', (d['id'],)):
        previous = json.loads(row[0])
        if previous.get('task') != d['task']:
            continue
        try:
            fields = _baseline_fields(previous, identity, info)
        except (KeyError, TypeError):
            continue
        if _baseline_signature(fields) != signature:
            continue
        old = hashlib.sha256(dump(fields).encode()).hexdigest()
        if old in seen:
            continue
        seen.add(old)
        legacy = lookup(old)
        if legacy:
            return legacy
    return None


def check(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, label, minimum=0, maximum=1e8, integer=False):
    check(type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum
          and (not integer or type(value) is int), f'{label} 必须是 {minimum} 至 {maximum} 的有效' + ('整数' if integer else '数值'))


def validate_tree(values, defaults, path):
    """Only accept existing numeric/boolean leaves. Never accept client-supplied model paths."""
    if isinstance(defaults, dict):
        check(isinstance(values, dict) and values.keys() == defaults.keys(), f'{path} 参数不完整或含未知字段')
        for key, default in defaults.items():
            validate_tree(values[key], default, f'{path}.{key}')
    elif type(defaults) is bool:
        check(type(values) is bool, f'{path} 必须为开关')
    elif type(defaults) in (int, float):
        number(values, path, -1e8 if path.endswith(('temperature_c', 'ground_z_m')) else 0,
               integer=type(defaults) is int)
    elif path == 'pole.measurement.mode':
        check(values in ('image_relative', 'world_3d'), '测角模式错误')
    elif path == 'static.model':
        check(values in ('elastic_catenary', 'shallow_parabola'), '索力模型错误')
    else:
        check(values == defaults, f'{path} 不能由客户端指定')


SCHEMA = '''
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS camera_labels(alias TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS analysis_parameters(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
 revision INTEGER NOT NULL, config TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS routes(id TEXT, version INTEGER, config TEXT NOT NULL, created REAL,
 PRIMARY KEY(id,version));
CREATE TABLE IF NOT EXISTS analysis_tasks(
 id TEXT PRIMARY KEY, route TEXT NOT NULL UNIQUE, task TEXT NOT NULL CHECK(task IN ('pole','marker')),
 name TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS archived_routes(id TEXT PRIMARY KEY, archived REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sources(md5 TEXT, original TEXT, identity TEXT,
 PRIMARY KEY(md5,original,identity));
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, route TEXT, version INTEGER, task TEXT,
 status TEXT, started REAL, ended REAL, pid INTEGER, note TEXT, baseline TEXT, request TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS cleared_runs(id TEXT PRIMARY KEY REFERENCES runs(id), files_pending INTEGER NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON runs(route) WHERE status IN ('starting','running','stopping');
CREATE TABLE IF NOT EXISTS results(id INTEGER PRIMARY KEY, run TEXT, kind TEXT, ts REAL, payload TEXT);
CREATE INDEX IF NOT EXISTS result_lookup ON results(run,kind,id);
CREATE INDEX IF NOT EXISTS result_time ON results(run,kind,ts,id);
CREATE TABLE IF NOT EXISTS assets(baseline TEXT, name TEXT, content BLOB, checksum TEXT,
 PRIMARY KEY(baseline,name));
CREATE TABLE IF NOT EXISTS baseline_versions(
 baseline TEXT PRIMARY KEY, signature TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 0);
CREATE UNIQUE INDEX IF NOT EXISTS active_baseline ON baseline_versions(signature) WHERE active=1;
'''


def valid_id(text):
    check(isinstance(text, str) and ID.fullmatch(text) and not os.path.isreserved(text),
          '编号使用 1–48 位英文、数字、下划线或短横线')


def read_config(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


class RouteService:
    def __init__(self, config_path, state=None, *, require_postgres=False):
        self.base = _merge_defaults(read_config(config_path))
        self.gateway_lock = threading.RLock()
        self.manager = None
        self.destination = None
        self.split_node = False
        self.home = Path(state or ROOT / 'local_state' / 'monitoring').resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db = self.home / 'monitoring.sqlite3'
        self.history = RunHistory(self.db)
        self.overview = OverviewTrends(self.db)
        self.force = read_config(ROOT / self.base['marker'].get('cable_force_config', 'cable_force.yaml'))
        self.pole = self.base['pole']
        self.marker = copy.deepcopy(self.base['marker'])
        self.marker.pop('cable_force_config', None)
        self.marker['alarm'].pop('keep_clips', None)
        self.marker['static_amp_limit_mm'] = float(self.marker['alarm']['amplitude_mm'])
        self.static = self.force['static_model']
        self.cameras = {c['id']: c for c in self.base['cameras']}
        from utils.result_store import SCHEMA as ALARM_SCHEMA
        with connection(self.db, require_postgres=require_postgres) as db:
            self.postgres = db.postgres
            if db.postgres:
                db.lock_write('schema')
            db.schema(SCHEMA + ALARM_SCHEMA + (node_dispatch.SCHEMA if db.postgres else ""))
            revision, params = self.parameters(db)
            for cam in self.cameras.values():
                valid_id(cam['id'])
                db.execute('INSERT INTO routes VALUES(?,1,?,?) ON CONFLICT(id,version) DO NOTHING',
                           (cam['id'], dump(self.with_parameters(self.template(cam), params) if revision else self.template(cam)), time.time()))

    def template(self, cam=None):
        cam = cam or {}
        cid = cam.get('id', '')
        url = str(cam.get('url', ''))
        # RTSP URLs in the original server config stay server-side, including credentials.
        if '://' in url:
            url = '@configured'
        task = cam.get('task', 'pole')
        m = self.base['models']['pole_seg' if task == 'pole' else 'marker_det']
        return copy.deepcopy(dict(id=cid, name=cid, location='', enabled=cam.get('enabled', True), task=task,
            url=url, device_id='', view='default', source_fps=cam.get('source_fps'),
            expected_count=cam.get('expected_count'),
            width=None, height=None, construction_temperature_c=None, construction_note='',
            use_construction=False, confidence=m.get('confidence', 0.25),
            undistort=task == 'pole' and camera_undistort(cam, self.pole['measurement']['mode']),
            calibration=cam.get('calibration') or {'K': [[None,0,None],[0,None,None],[0,0,1]],
                'dist': [None]*5, 'R': [[None]*3 for _ in range(3)], 't': [None]*3},
            pole=self.pole, marker=self.marker, static=self.static,
            force_enabled=self.force.get('enabled', False), spans=self.force['paired_spans']))

    def files(self):
        # Limit the file picker to project videos, never unrestricted server paths.
        paths = list(ROOT.glob('*.mp4'))
        for d in ('pole_video', 'marker_video'):
            paths.extend((ROOT/d).rglob('*.mp4'))
        paths.extend(ROOT / str(c['url']) for c in self.cameras.values() if '://' not in str(c['url']))
        return sorted({p.resolve().relative_to(ROOT).as_posix() for p in paths
                       if p.is_file() and p.resolve().is_relative_to(ROOT)
                       and p.suffix.lower() in ('.mp4','.avi','.mov','.mkv','.webm')})

    def source(self, data):
        url = data['url']
        check(isinstance(url, str) and 0 < len(url) < 1024, '请选择视频文件或配置 RTSP 地址')
        if url == '@configured':
            original = self.cameras.get(data['id'], {}).get('url', '')
            check('://' in str(original), '找不到原有摄像头配置')
            return original
        if url.startswith(('rtsp://', 'rtsps://')):
            u = urlsplit(url)
            check(u.hostname and not u.username and not u.password and '@' not in u.netloc
                  and not u.query and not u.fragment and not any(c.isspace() for c in url),
                  'RTSP 请使用无账号、密码和令牌的网关地址，含凭据的地址只允许服务端配置')
            check(data['device_id'].strip(), '实时相机需填写稳定的设备编号及通道')
            if u.hostname in ('127.0.0.1', 'localhost', '::1') and u.port == 18554:
                camera = media_gateway.camera_id(url)
                if camera not in media_gateway.registry()['cameras']:
                    view = self.manager.snapshot() if self.manager else {}
                    raise ValueError(view.get('error') or '网关没有这条主码流，请刷新并选择已登记的连接，或检查媒体网关服务')
                check(data['device_id'] == camera, '设备号必须与网关登记的编号一致')
            return url
        check(url in self.files(), '仅可选择服务器视频清单中的文件')
        return str(ROOT / url)

    def parameters(self, db):
        row = db.execute('SELECT revision,config FROM analysis_parameters WHERE singleton=1').fetchone()
        if row:
            return row['revision'], json.loads(row['config'])
        base = self.template()
        params = {k: base[k] for k in SHARED}
        params.update(undistort=base['undistort'], pole_confidence=base['confidence'],
                      marker_confidence=self.template({'task': 'marker'})['confidence'])
        return 0, params

    @staticmethod
    def with_parameters(source, params):
        task = source['task']
        check(task in ('pole', 'marker'), '请选择分析任务')
        # Correction belongs to the lens, not to the shared analysis parameters.
        relative = params['pole']['measurement']['mode'] == 'image_relative'
        effective = dict(source, **{k: params[k] for k in SHARED}, confidence=params[task + '_confidence'])
        # Remember an enabled relative-mode preference while 3D uses point correction.
        saved = effective.pop('relative_undistort', False)
        correction = task == 'pole' and source['undistort']
        if task == 'pole' and source.get('pole', {}).get('measurement', {}).get('mode') == 'world_3d':
            correction = saved
        if correction and not relative:
            effective['relative_undistort'] = True
        effective['undistort'] = relative and correction
        return effective

    def validate_parameters(self, d):
        check(isinstance(d, dict) and set(d) == {*SHARED, 'pole_confidence', 'marker_confidence', 'undistort'},
              '基础参数不完整，请刷新')
        for key in ('pole_confidence', 'marker_confidence'):
            number(d[key], '检测置信度', 0.001, 1)
        for key in ('undistort', 'force_enabled', 'use_construction'):
            check(type(d[key]) is bool, '开关格式错误')
        check(isinstance(d['construction_note'], str) and len(d['construction_note']) <= 160, '施工备注过长')
        if d['construction_temperature_c'] is not None:
            number(d['construction_temperature_c'], '施工温度', -90, 100)
        if d['use_construction']:
            check(d['construction_temperature_c'] is not None and d['construction_note'].strip(), '使用施工温度时必须有数值及来源')
        validate_tree(d['pole'], self.pole, 'pole')
        validate_tree(d['marker'], self.marker, 'marker')
        validate_tree(d['static'], self.static, 'static')
        check(isinstance(d['spans'],list) and 1 <= len(d['spans']) <= 64, '请配置 1–64 个跨')
        for span in d['spans']:
            check(set(span) == {'id','low','high','L_m'}, '跨参数格式错误')
            for k in ('id','low','high'):
                valid_id(span[k])
            number(span['L_m'],'跨长',0.01,10000)
        p = d['pole']
        check(not d['undistort'] or p['measurement']['mode']=='image_relative', '三维反投影不能重复去畸变')
        number(p['sample_fps'], '采样帧率', 0.01, 240)
        number(p['measurement']['ransac_iterations'],'迭代次数',1,10000,True)
        for k in ('frames','relative_frames'):
            number(p['baseline'][k], '基准帧数', 1, 10000, True)
        number(p['filter']['alpha'], '滤波系数', 0, 1)
        check(not p['filter']['enabled'] or p['filter']['alpha'] > 0, '启用滤波时，滤波系数须大于 0')
        f, c = d['marker']['fft'], d['marker']['calibration']
        number(c['real_diameter_mm'],'靶标直径',0.01,10000)
        number(c['frames'],'标定帧数',1,10000,True)
        number(c['min_frames'],'最少标定帧数',1,c['frames'],True)
        number(f['window_s'],'频谱窗口',0.1,3600)
        number(f['min_span_s'],'最短覆盖',0,f['window_s'])
        number(f['min_samples'],'最少样本',2,1000000,True)
        number(d['static']['design_temperature_c'],'模型参考温度',-90,100)
        with tempfile.TemporaryDirectory(dir=self.home) as tmp:
            load_force_config(self.write_force(d,Path(tmp)))
        dump(d)

    def save_parameters(self, data):
        params = data['parameters']
        self.validate_parameters(params)
        # The worker, alarm review and plots all join a run to its exact route revision.
        # Publish snapshots atomically, never edit a revision referenced by a past run.
        with connection(self.db) as db:
            db.lock_write('parameters')
            revision, previous = self.parameters(db)
            check(data['revision'] == revision, '基础参数已更新，请刷新后再修改')
            count = 0
            for row in self.published(db):
                config = self.with_parameters(json.loads(row['config']), params)
                if dump(config) != row['config']:
                    db.execute('INSERT INTO routes VALUES(?,?,?,?)',
                               (row['id'], row['version']+1, dump(config), time.time()))
                    count += 1
            if not revision or previous != params:
                revision += 1
                db.execute("""INSERT INTO analysis_parameters VALUES(1,?,?) ON CONFLICT(singleton)
                              DO UPDATE SET revision=excluded.revision,config=excluded.config""", (revision, dump(params)))
        return dict(revision=revision, updated=count)

    def validate(self, d):
        optional = {'relative_undistort', 'live_roi', 'expected_count'}
        check(isinstance(d, dict) and d.keys() - optional == self.template().keys() - optional, '路线参数不完整，请刷新')
        if d.get('expected_count') is not None:
            from utils.target_guard import layout
            number(d['expected_count'], '预期目标数量', 1, 512, True)
            if d['task'] == 'marker' and isinstance(d['spans'], list):
                layout('marker', d['expected_count'], d['spans'])
        if 'relative_undistort' in d:
            check(d['relative_undistort'] is True and d['task']=='pole' and d['pole']['measurement']['mode']=='world_3d', '去畸变偏好设置错误')
        valid_id(d['id'])
        for key in ('name','location','construction_note','device_id','view'):
            check(isinstance(d[key], str) and len(d[key]) <= 160, '名称或备注格式错误')
        check(d['name'].strip() and d['view'].strip(), '请填写显示名称和视角')
        for key in ('enabled','undistort','force_enabled','use_construction'):
            check(type(d[key]) is bool, '启用选项格式错误')
        url = self.source(d)
        check(d['task'] in ('pole','marker'), '请选择分析任务')
        number(d['confidence'], '置信度', 0.001, 1)
        if d['source_fps'] is not None:
            number(d['source_fps'], '源帧率', 0.01, 500)
        if d['width'] is not None or d['height'] is not None:
            for k in ('width','height'):
                number(d[k], '标定尺寸', 1, 32768, True)
        params = {k: d[k] for k in SHARED}
        self.validate_parameters(dict(params, pole_confidence=d['confidence'], marker_confidence=d['confidence'],
                                      undistort=d['undistort']))
        if d['task'] == 'pole':
            self.validate_calibration(d)
        else:
            check(not d['undistort'], '支架任务不支持整帧去畸变')
        _validate_cameras({'cameras':[self.camera(d,url)], 'pole':d['pole']})
        dump(d)
        return url

    @staticmethod
    def validate_calibration(d):
        p, cal = d['pole'], d['calibration']
        if p['measurement']['mode'] == 'image_relative' and d['undistort'] is False:
            # Retain previous lens settings for later edits, but never send them to the worker.
            check(cal is None or (isinstance(cal,dict) and set(cal) <= {'K','dist','R','t'}), '标定字段错误')
            return
        check(isinstance(cal,dict) and set(cal) <= {'K','dist','R','t'}, '标定字段错误')
        check(isinstance(cal.get('K'), list) and len(cal['K']) == 3 and
              all(isinstance(row, list) and len(row) == 3 for row in cal['K']), '内参矩阵 K 必须为 3×3')
        check(isinstance(cal.get('dist'), list), '请填写畸变系数')
        check(len(cal['dist']) in (4,5,8,12,14), '畸变系数长度应为 4、5、8、12 或 14')
        for v in cal['dist']:
            number(v, '畸变系数', -1e6, 1e6)
        for row in cal['K']:
            for v in row:
                number(v,'相机内参',-1e6,1e6)
        check(cal['K'][0][0]>0 and cal['K'][1][1]>0 and cal['K'][2]==[0,0,1], 'K 焦距须为正，末行为 0,0,1')
        if p['measurement']['mode'] == 'world_3d':
            import numpy as np
            check(not d['undistort'], '三维反投影不能重复去畸变')
            check(isinstance(cal.get('R'), list) and len(cal['R']) == 3 and
                  all(isinstance(row, list) and len(row) == 3 and
                      all(type(x) in (int, float) and math.isfinite(x) for x in row) for row in cal['R']),
                  '三维反投影需要在数据管理中填写外参 R')
            R = np.asarray(cal['R'], dtype=float)
            check(R.shape==(3,3) and np.allclose(R.T@R,np.eye(3),atol=1e-4) and np.linalg.det(R)>0, 'R 应为有效旋转矩阵')
            check(isinstance(cal.get('t'), list) and len(cal['t'])==3 and all(type(x) in (int,float) and math.isfinite(x) for x in cal['t']), '外参 t 无效')

    def camera(self,d,url):
        cam = dict(id=d['id'], enabled=True, url=url, task=d['task'], undistort=d['undistort'],
                   expected_count=d.get('expected_count'))
        if d['task']=='pole' and (d['undistort'] or d['pole']['measurement']['mode']=='world_3d'):
            cam['calibration']=d['calibration']
        if d['source_fps'] is not None:
            cam['source_fps']=d['source_fps']
        return cam

    def write_force(self,d,folder):
        f = copy.deepcopy(self.force)
        f.update(static_model=dict(d['static']),paired_spans=d['spans'],enabled=d['force_enabled'])
        if d['use_construction']:
            f['static_model']['design_temperature_c']=d['construction_temperature_c']
        f['structure']['spans'][0]['L']=d['spans'][0]['L_m']
        path = folder/'cable_force.yaml'
        path.write_text(yaml.safe_dump(f,allow_unicode=True),encoding='utf8')
        return path

    def wait_for_stream(self, name):
        # Check the local relay only. A new registration can precede upstream readiness.
        deadline = time.monotonic() + 4
        while not camera_manager.ready(name):
            view = self.manager.snapshot() if self.manager else {}
            if view.get('error'):
                raise ValueError(view['error'])
            reason = next((d.get('reason') for d in view.get('devices', []) if d['id'] == name), None)
            if reason:
                raise ValueError('主码流未就绪：' + reason + ' 可在“修改连接”中更正。')
            if time.monotonic() >= deadline:
                raise ValueError('主码流未就绪。请稍后再点“测试首帧”；若仍离线，请在“修改连接”中核对 RTSP 地址、账号和通道。')
            time.sleep(.4)

    def probe(self,d, preview=True):
        import cv2
        url=self.source(d)
        relay = media_gateway.camera_id(url)
        if relay:
            self.wait_for_stream(relay)
        timeout = 10000 if relay else 6000
        cap=cv2.VideoCapture(url,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,timeout,cv2.CAP_PROP_READ_TIMEOUT_MSEC,timeout])
        try:
            ok,frame=cap.read()
            if not ok or frame is None:
                if relay:
                    self.wait_for_stream(relay)
                    raise ValueError('网关已接通主码流，但未解码出首帧。请重试，并检查视频编码、关键帧间隔及画面是否正常。')
                if '://' in url:
                    raise ValueError('无法读取摄像头首帧，请检查网络、码流地址和视频编码。')
                raise ValueError('无法读取视频文件首帧，请检查文件是否完整、编码是否受支持。')
            fps=cap.get(cv2.CAP_PROP_FPS)
            code=int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xffffffff
            codec=code.to_bytes(4,'little').decode('ascii','ignore').strip('\0 ')
            result=dict(codec=codec if codec and codec.isprintable() else '未知',width=frame.shape[1],height=frame.shape[0],fps=round(fps,4) if math.isfinite(fps) else 0)
            if preview:
                def image(a):
                    w=min(720,a.shape[1]); small=cv2.resize(a,(w,round(w*a.shape[0]/a.shape[1])))
                    return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',small)[1]).decode()
                result['image']=image(frame)
                cal=d.get('calibration') or {}
                if (d['task']=='pole' and d['undistort'] and cal.get('K') and cal.get('dist') and
                        all(type(x) in (float,int) for x in sum(cal['K'],[]) + cal['dist'])):
                    import numpy as np
                    self.validate_calibration(d)
                    result['corrected']=image(cv2.undistort(frame,np.array(cal['K'],float),np.array(cal['dist'],float)))
            return result
        finally:
            cap.release()

    def published(self, db):
        return db.execute('''SELECT id,version,config FROM routes r
            WHERE version=(SELECT MAX(version) FROM routes WHERE id=r.id)
            AND NOT EXISTS (SELECT 1 FROM archived_routes a WHERE a.id=r.id)
            ORDER BY id''').fetchall()

    def catalogue(self):
        with connection(self.db) as db:
            revision, params = self.parameters(db)
            routes, pending = [], []
            for row in self.published(db):
                cfg = dict({'location': ''}, **json.loads(row['config']))
                cfg.pop('live_roi', None)  # Ignore retired region settings in existing revisions.
                effective = self.with_parameters(cfg, params)
                if effective != cfg:
                    pending.append(cfg['name'])
                item = dict(version=row['version'], config=cfg)
                url = cfg['url'] if cfg['url'] != '@configured' else self.cameras.get(cfg['id'], {}).get('url')
                if gateway := media_gateway.camera_id(url):
                    item['gateway'] = gateway
                if cfg['task'] == 'pole':
                    try:
                        self.validate_calibration(effective)
                    except ValueError as exc:
                        item['calibration_error'] = str(exc)
                routes.append(item)
            labels = dict(db.execute('SELECT alias,name FROM camera_labels').fetchall())
            tasks = [dict(t) for t in db.execute('SELECT id,route,task,name FROM analysis_tasks ORDER BY created,id')]
            return dict(routes=routes, tasks=tasks, parameters=params, revision=revision, pending=pending,
                        per_source_undistort=True,
                        template=self.with_parameters(dict(self.template(), undistort=False), params), files=self.files(),
                        gateways=[dict(id=c, name=labels.get(c), url=media_gateway.RTSP+c) for c in media_gateway.registry()['cameras']])

    def preview_file(self, cid, version):
        valid_id(cid)
        with connection(self.db) as db:
            self.require_current(db, cid)
            row = db.execute('SELECT version,config FROM routes WHERE id=? ORDER BY version DESC LIMIT 1', (cid,)).fetchone()
        check(row and str(row['version']) == version, '数据源已更新，请刷新列表')
        cfg = json.loads(row['config'])
        check(not alarm_actions.live(cfg), '仅允许预览已保存的视频文件')
        return Path(self.source(cfg))

    def display_names(self):
        with connection(self.db) as db:
            configs = [json.loads(row['config']) for row in self.published(db)]
            labels = dict(db.execute('SELECT alias,name FROM camera_labels').fetchall())
        labels.update({alias: cfg['name'] for cfg in configs if (alias := media_gateway.camera_id(cfg['url']))})
        return {cfg['id']: cfg['name'] for cfg in configs}, labels

    @staticmethod
    def save_camera_label(db, alias, name):
        db.execute('''INSERT INTO camera_labels(alias,name) VALUES(?,?)
                      ON CONFLICT(alias) DO UPDATE SET name=excluded.name''', (alias, name))

    def archive(self, cid, version):
        valid_id(cid)
        with connection(self.db) as db:
            db.lock_write('route:' + cid)
            self.require_current(db, cid)
            latest = db.execute('SELECT MAX(version) FROM routes WHERE id=?', (cid,)).fetchone()[0]
            check(latest is not None and latest == version, '路线已更新，请刷新后移除')
            active = db.execute("SELECT 1 FROM runs WHERE route=? AND status IN ('starting','running','stopping')", (cid,)).fetchone()
            check(not active, '请先停止这条路线的分析并等待收尾')
            db.execute('DELETE FROM analysis_tasks WHERE route=?', (cid,))
            db.execute('INSERT INTO archived_routes VALUES(?,?)', (cid, time.time()))
        return {'id': cid}

    def require_current(self, db, cid):
        check(not db.execute('SELECT 1 FROM archived_routes WHERE id=?', (cid,)).fetchone(),
              '此路线已移除；添加时请使用新的路线编号')

    def publish(self,d,version):
        valid_id(d['id'])
        with connection(self.db) as db:
            self.require_current(db, d['id'])
            revision, params = self.parameters(db)
            d = self.with_parameters(d, params)
            d.setdefault('location', '')
            d.pop('live_roi', None)
        if d['task'] == 'pole' and d['pole']['measurement']['mode'] == 'image_relative':
            # Do not turn blank UI placeholders into new calibration/baseline identities.
            cal = d.get('calibration')
            if d['undistort'] is False and (cal is None or cal == self.template()['calibration']):
                d['calibration'] = {}
            if isinstance(cal, dict) and cal.get('R') == [[None]*3]*3 and cal.get('t') == [None]*3:
                d['calibration'] = {k: v for k, v in cal.items() if k not in ('R','t')}
        self.validate(d)
        if d['enabled']:
            info=self.probe(d,False)
            check(not d['width'] or (d['width'],d['height'])==(info['width'],info['height']),
                  '画面与登记尺寸不一致，请核实标定分辨率')
            check(d['source_fps'] or info['fps']>0,'视频没有可信帧率，请填写源帧率')
        with connection(self.db) as db:
            db.lock_write('route:' + d['id'])
            self.require_current(db, d['id'])
            check(self.parameters(db)[0] == revision, '基础参数已更新，请刷新')
            check(not any(row['id'] != d['id'] and json.loads(row['config'])['name'].strip().casefold() == d['name'].strip().casefold()
                          for row in self.published(db)), '显示名称已存在，请编辑原数据或使用其他名称')
            last=db.execute('SELECT version,config FROM routes WHERE id=? ORDER BY version DESC LIMIT 1',(d['id'],)).fetchone()
            check((last['version'] if last else 0)==version, '路线已更新或编号已存在，请刷新')
            if alias := media_gateway.camera_id(d['url']):
                self.save_camera_label(db, alias, d['name'])
            if not last or dump(d)!=last['config']:
                version+=1
                db.execute('INSERT INTO routes VALUES(?,?,?,?)',(d['id'],version,dump(d),time.time()))
        return {'version':version}

    def start(self,cid,version,request,create_baseline=False,task=None):
        valid_id(cid)
        valid_id(request)
        with connection(self.db) as db:
            self.require_current(db, cid)
            existing=db.execute('SELECT id,task FROM runs WHERE request=? AND route=? AND version=?',(request,cid,version)).fetchone()
            if existing:
                check(task is None or existing['task'] == task, '数据源与所选任务类型不匹配')
                return {'id': existing['id']}
            row=db.execute('SELECT * FROM routes WHERE id=? ORDER BY version DESC LIMIT 1',(cid,)).fetchone()
            check(row and row['version']==version,'请刷新并选择已发布的最新版本')
            d=dict({'location': ''}, **json.loads(row['config']))
            check(task is None or d['task'] == task, '数据源与所选任务类型不匹配，请重新选择')
            check(d['enabled'],'停用路线无法启动')
            check(self.with_parameters(d, self.parameters(db)[1]) == d,
                  '此数据源沿用旧参数，请在参数设置中核对并保存统一基础参数')
        url=self.validate(d)
        info=self.probe(d,False)
        check(not d['width'] or (d['width'],d['height'])==(info['width'],info['height']), '实际分辨率与登记不符')
        live='://' in url
        if live:
            original=d['device_id'] or cid
            identity=original
        else:
            original=Path(url).name
            with open(url,'rb') as f:
                identity=hashlib.file_digest(f,'sha256').hexdigest()
        key=hashlib.md5(original.encode(),usedforsecurity=False).hexdigest()
        signature = _baseline_signature(_baseline_fields(d, identity, info))
        rid=uuid.uuid4().hex
        folder=self.home/rid
        cfg=copy.deepcopy(self.base)
        cfg['cameras']=[self.camera(d,d['url'] if live else url)]
        cfg['pole'],cfg['marker']=d['pole'],dict(d['marker'])
        cfg['models']['pole_seg' if d['task']=='pole' else 'marker_det']['confidence']=d['confidence']
        cfg['runtime'].update(output_dir=str(folder/'output'),display=False,managed_run=rid)
        if not live:
            cfg['runtime']['file_size_px'] = [info['width'], info['height']]
        cfg.pop('dashboard',None)
        with connection(self.db) as db:
            db.lock_write('route:' + cid)
            self.require_current(db, cid)
            existing=db.execute('SELECT id,task FROM runs WHERE request=? AND route=? AND version=?',(request,cid,version)).fetchone()
            if existing:
                check(task is None or existing['task'] == task, '数据源与所选任务类型不匹配')
                return {'id': existing['id']}
            check(db.execute('SELECT MAX(version) FROM routes WHERE id=?',(cid,)).fetchone()[0]==version,'路线已更新')
            other=db.execute("SELECT * FROM runs WHERE route=? AND status IN ('starting','running','stopping')",(cid,)).fetchone()
            if other:
                check(not create_baseline, '已有其他运行，请刷新后再初始化')
                check(other['version']==version and other['status']!='stopping','请先停止旧任务并等待收尾')
                return {'id':other['id']}
            if self.split_node:
                from utils.algorithm_node import read_health
                check(read_health(self.home, self.destination)['online'],
                      '算法服务未就绪，请启动算法服务并检查 PostgreSQL 后重试')
            db.execute('INSERT INTO sources VALUES(?,?,?) ON CONFLICT(md5,original,identity) DO NOTHING',(key,original,identity))
            # Publish a fresh generation only after successful collection.
            if create_baseline is True:
                baseline = hashlib.sha256((signature + rid).encode()).hexdigest()
                db.execute('INSERT INTO baseline_versions(baseline,signature) VALUES(?,?)', (baseline, signature))
                assets = []
            else:
                baseline = _matching_baseline(db, d, identity, info, signature)
                if not baseline:
                    return {'requires_baseline': True}
                assets = db.execute('SELECT * FROM assets WHERE baseline=?', (baseline,)).fetchall()
                if not assets:
                    return {'requires_baseline': True}
                files = {}
                for a in assets:
                    name = a['name']
                    check(Path(name).name == name and hashlib.sha256(a['content']).hexdigest() == a['checksum'],
                          '基准文件损坏，禁止启动')
                    files[name] = a['content']
                check('init_state.json' in files and 'init_frame.jpg' in files, '底库不完整，禁止启动')
                lb.saved_targets(files['init_state.json'], cid, d['task'], d['pole']['measurement']['mode'])
            cfg['runtime']['init'].update(persist=True, restore_only=bool(assets))
            if live:
                cfg['runtime']['capture']['live_baseline'] = dict(restore=bool(assets), size=[info['width'],info['height']])
            folder.mkdir()
            if assets:
                target=folder/'output'/d['task']/cid/'init'
                target.mkdir(parents=True)
                for a in assets:
                    (target/a['name']).write_bytes(a['content'])
            cfg['marker']['cable_force_config']=str(self.write_force(d,folder))
            path=folder/'config.yaml'
            path.write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf8')
            db.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                       (rid,cid,version,d['task'],'starting',time.time(),None,None,'等待实时基准复核' if live and assets else '已载入基准' if assets else '手动初始化底库',baseline,request))
            if self.split_node:
                node_dispatch.enqueue(db, self.destination, rid, version, 'start')
                return {'id': rid}
        try:
            self.launch(rid, url)
        except OSError:
            with connection(self.db) as db:
                db.execute("UPDATE runs SET status='failed',note='后台进程启动失败',ended=? WHERE id=?",(time.time(),rid))
            raise
        return {'id':rid}

    def launch(self, rid, url):
        folder = self.home / rid
        path = folder / 'config.yaml'
        live = '://' in url
        env={k:v for k,v in os.environ.items() if not k.startswith('PV_ALARM_')}
        env.update(PYTHONUTF8='1', PV_ANALYSIS_SOURCE=url if live else '',
                   PV_MANAGED_NODE_TARGET=self.destination if self.split_node else '')
        with (folder/'run.log').open('wb') as log:
            return subprocess.Popen([sys.executable,'-u',str(ROOT/'main.py'),'--managed','--config',str(path)],cwd=ROOT,
                             stdout=log,stderr=subprocess.STDOUT,env=env,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

    def stop(self,rid):
        with connection(self.db) as db:
            db.lock_write('claim:' + rid)
            row=db.execute('SELECT * FROM runs WHERE id=?',(rid,)).fetchone()
            check(row,'不存在的任务')
            if db.postgres and row['status'] in ACTIVE:
                start = db.execute("SELECT target,phase FROM node_commands WHERE run=? AND action='start'", (rid,)).fetchone()
                if start and start['phase'] == 'pending':
                    db.execute("UPDATE node_commands SET phase='cancelled' WHERE run=?", (rid,))
                    db.execute("UPDATE runs SET status='stopped',ended=? WHERE id=?", (time.time(), rid))
                    return {'id':rid}
                if self.split_node and start and self.destination == start['target']:
                    node_dispatch.enqueue(db, self.destination, rid, row['version'], 'stop')
                    db.execute("UPDATE runs SET status='stopping' WHERE id=? AND ended IS NULL", (rid,))
                    return {'id':rid}
            # Compatibility for runs created outside the resident node.
            if row['status'] in ACTIVE:
                (self.home/row['id']/'STOP').touch()
                db.execute("UPDATE runs SET status='stopping' WHERE id=? AND ended IS NULL",(rid,))
        return {'id':rid}

    def status(self):
        if not self.postgres:
            return self._status()
        from utils.postgres_backup import daily_folders
        from utils.upload_queue import folders, pending
        import sqlite3
        try:
            queued = sum(pending(folder) for folder in folders(self.home))
        except (sqlite3.Error, OSError):
            queued = None
        backup = next(daily_folders(self.home.parent / 'backups' / 'postgres'), None)
        try:
            result = self._status()
            result['online'] = True
        except RuntimeError:
            result = dict(database='postgresql', online=False, runs=[])
        if self.split_node:
            from utils.algorithm_node import read_health
            result['algorithm_node'] = read_health(self.home, self.destination)
            if not result['online']:
                result['algorithm_node']['online'] = False
        result.update(queued=queued, last_backup=backup[1].timestamp() if backup else None)
        return result

    def _run_folder(self, rid):
        check(isinstance(rid, str) and re.fullmatch(r'[0-9a-f]{32}', rid), '无效的运行编号')
        folder = self.home / rid
        check(folder.resolve() == folder and not folder.is_symlink() and not folder.is_junction(),
              '运行目录不是受管目录，未清除')
        return folder

    def clear_run(self, rid, confirmed):
        check(isinstance(rid, str) and re.fullmatch(r'[0-9a-f]{32}', rid), '无效的运行编号')
        result = self._clear_runs(rid, confirmed)
        return {'files_pending': bool(result['files_pending'])}

    def _clear_runs(self, rid, confirmed):
        from utils.upload_queue import FILE, pending

        check(confirmed is True, '请确认清除运行数据')
        with self.gateway_lock:
            with connection(self.db, require_postgres=self.postgres) as db:
                db.lock_write('clear-runs')
                if rid is None:
                    rows = db.execute('''SELECT r.id,r.status,r.ended FROM runs r
                        WHERE NOT EXISTS (SELECT 1 FROM cleared_runs c WHERE c.id=r.id AND c.files_pending=0)
                        ORDER BY r.id''').fetchall()
                else:
                    rows = db.execute('SELECT id,status,ended FROM runs WHERE id=?', (rid,)).fetchall()
                    check(rows, '未找到运行记录')
                check(all(r['ended'] is not None and r['status'] in ('completed', 'stopped', 'failed') for r in rows),
                      '只可清除已结束的运行，请先停止分析并等待收尾')
                ids = [r['id'] for r in rows]
                for run in ids:
                    folder = self._run_folder(run)
                    if db.postgres:
                        db.lock_write('result:' + run)
                    check(not (folder / FILE).exists() or not pending(folder), '有运行仍有待补传数据，请稍后再清除')
                    check(not db.execute("""SELECT 1 FROM alarm_actions a JOIN results r ON r.id=a.alarm_id
                        WHERE r.run=? AND a.action='notify' AND a.note='sending' LIMIT 1""", (run,)).fetchone(),
                          '有运行存在未完成的告警发送记录，请先核对发送状态')
                for run in ids:
                    for sql in (
                        'DELETE FROM alarm_actions WHERE alarm_id IN (SELECT id FROM results WHERE run=?)',
                        'DELETE FROM managed_alarm_jobs WHERE run=?',
                        'DELETE FROM managed_alarm_active WHERE run=?',
                        'DELETE FROM current_snapshots WHERE run=?',
                        'DELETE FROM results WHERE run=?',
                    ):
                        db.execute(sql, (run,))
                    # Retain run provenance and upload cursor for baseline safety and deduplication.
                    db.execute('INSERT INTO cleared_runs VALUES(?,1) ON CONFLICT(id) DO NOTHING', (run,))
            done = []
            for run in ids:
                try:
                    folder = self._run_folder(run)
                    if folder.exists():
                        shutil.rmtree(folder)
                except (OSError, ValueError):
                    continue
                done.append(run)
            if done:
                with connection(self.db, require_postgres=self.postgres) as db:
                    for run in done:
                        db.execute('UPDATE cleared_runs SET files_pending=0 WHERE id=?', (run,))
            return {'cleared': len(ids), 'files_pending': len(ids) - len(done)}

    def _status(self):
        # Only the worker knows the analysis interval; run timestamps include setup and export.
        timing = """CASE WHEN r.status='completed' THEN (
            SELECT m.payload FROM results m WHERE m.run=r.id AND m.kind='analysis_timing'
            ORDER BY m.id DESC LIMIT 1) END AS timing"""

        def with_elapsed(row):
            item = dict(row)
            payload = item.pop('timing')
            item['analysis_elapsed_s'] = json.loads(payload)['elapsed_s'] if payload else None
            return item

        with connection(self.db, require_postgres=self.postgres) as db:
            # Task state must not depend on the 20-row history limit. Match the
            # currently published file, not just the camera ID or revision.
            if db.postgres:
                db.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
            else:
                db.execute('BEGIN')
            files = db.execute(f'''{visible_runs(db)}
                SELECT r.id,r.route,r.task,r.status,r.usable,attempt.status AS retry_status,{timing}
                FROM visible_runs r JOIN routes v ON v.id=r.route
                LEFT JOIN runs attempt ON attempt.id=r.last_attempt AND attempt.id<>r.id
                WHERE r.file_url={source_url(db, 'v')}
                  AND v.version=(SELECT MAX(version) FROM routes WHERE id=r.route)''').fetchall()
            rows=db.execute(f'''{visible_runs(db)}
                SELECT r.*,c.files_pending,v.config AS snapshot_config,{timing} FROM runs r
                LEFT JOIN routes v ON v.id=r.route AND v.version=r.version LEFT JOIN cleared_runs c ON c.id=r.id
                WHERE r.status IN ('starting','running','stopping') OR c.files_pending=1
                   OR r.id IN (SELECT id FROM visible_runs ORDER BY started DESC,id DESC LIMIT 20)
                ORDER BY r.started DESC,r.id DESC''').fetchall()
            out=[]
            for r in rows:
                item = with_elapsed(r)
                snapshot = json.loads(item.pop('snapshot_config') or '{}')
                item['name'] = snapshot.get('name', r['route'])
                url = snapshot.get('url') or ''
                item['is_file'] = bool(url and url != '@configured' and '://' not in url)
                review=lb.read_report(self.home/r['id']) if not r['files_pending'] else {}
                if review:
                    item['baseline_review']=review
                    item['note']=review['detail'] if r['ended'] is None else item['note']
                    init=self.home/r['id']/'output'/r['task']/r['route']/'init'
                    item['review_images']={key:f"/api/route-image/{r['id']}/{name}" for key,name in [('reference',lb.REFERENCE),('current',lb.CURRENT)] if (init/name).is_file()}
                if self.split_node and r['ended'] is None:
                    stop = db.execute("SELECT phase FROM node_commands WHERE run=? AND action='stop'", (r['id'],)).fetchone()
                    item['stop_pending'] = bool(stop and stop['phase'] == 'pending')
                    if stop and stop['phase'] == 'expired':
                        item['note'] = '算法未及时领取停止指令，请检查服务状态后重试'
                item['counts']={a:b for a,b in db.execute('SELECT kind,COUNT(*) FROM results WHERE run=? GROUP BY kind',(r['id'],))}
                item['counts'].pop('analysis_timing', None)
                item['pending_alarms']=db.execute('SELECT COUNT(*) FROM managed_alarm_jobs WHERE run=? AND processed_at IS NULL',(r['id'],)).fetchone()[0]
                item['alarms']=[json.loads(a[0]) for a in db.execute("SELECT payload FROM results WHERE run=? AND kind='alarm' ORDER BY id DESC LIMIT 30",(r['id'],))]
                out.append(item)
            return {'runs':out, 'file_runs':[with_elapsed(r) for r in files], 'database': 'postgresql' if db.postgres else 'sqlite'}

    def latest(self, run_id=None):
        # An explicit historical selection must never fall through to a different run.
        condition = "r.id=?" if run_id else """r.id IN (SELECT id FROM visible_runs)
            AND NOT EXISTS (SELECT 1 FROM visible_runs newer WHERE newer.route=r.route
            AND (newer.started>r.started OR (newer.started=r.started AND newer.id>r.id)))"""
        with connection(self.db) as db:
            rows = db.execute(f"""{'' if run_id else visible_runs(db)}
                SELECT r.*,v.config,s.payload snapshot,
                (SELECT COUNT(*) FROM assets a WHERE a.baseline=r.baseline) AS asset_count
                FROM runs r
                JOIN routes v ON v.id=r.route AND v.version=r.version
                LEFT JOIN current_snapshots s ON s.run=r.id
                WHERE NOT EXISTS (SELECT 1 FROM cleared_runs c WHERE c.id=r.id) AND {condition}
                ORDER BY CASE WHEN r.status IN ('starting','running','stopping') THEN 0 ELSE 1 END,
                         r.started DESC,r.id DESC""", (run_id,) if run_id else ())
            return {r['route']:dict(r,config=json.loads(r['config']),
                                    snapshot=json.loads(r['snapshot']) if r['snapshot'] is not None else None)
                    for r in rows}

    def records(self):
        with connection(self.db) as db:
            rows=db.execute(f"""{visible_runs(db)}
                SELECT a.id,a.run,a.payload,r.route,r.task,r.version,v.config,j.processed_at
                FROM results a {alarm_run_join(db)} JOIN routes v ON v.id=r.route AND v.version=r.version
                LEFT JOIN managed_alarm_jobs j ON j.alarm_id=a.id AND j.run=a.run
                WHERE a.kind='alarm' ORDER BY a.id DESC LIMIT 500""").fetchall()
            history = {}
            if rows:
                ids = [r['id'] for r in rows]
                params = ','.join('?' for _ in ids)
                for item in db.execute(f'SELECT * FROM alarm_actions WHERE alarm_id IN ({params}) ORDER BY at', ids):
                    history.setdefault(item['alarm_id'], {})[item['action']] = dict(item)
        notifications = dingtalk_notify.current(self.home, include_targets=True) if rows else None
        targets = notifications.get('targets', []) if notifications else []
        out=[]
        for row in reversed(rows):
            info=json.loads(row['payload'])
            hits=info['hits']
            notice=alarm_actions.notice_for(row, info)
            kind='pole' if row['task']=='pole' else ('vibration' if len(hits)>1 else hits[0]['metric'].split('_')[0])
            unit='°' if kind=='pole' else ' mm'
            if hits[0].get('metric') == 'target_count':
                kind = row['task'] + '_count'
                desc = hits[0]['detail']
            else:
                desc='；'.join(f"{h['label']} {h['value']:.2f}{unit}（阈值 {h['limit']}{unit}）" for h in hits)
            if info['t0'] is not None:
                desc+=f" · 窗口 {info['t0']:g}–{info['t1']:g} s，图片为窗内代表帧"
            group = notifications['group'] if notifications else None
            actions = history.get(row['id'], {})
            with_image = bool(notifications and dingtalk_notify.with_image(notifications))
            hosted = bool(notifications and dingtalk_notify.app_mode(notifications))
            preview = bool(group and info['image'] and 'ack' in actions and 'notify' not in actions and 'resolve' not in actions)
            out.append(dict(id='run-'+str(row['id']),type=kind,ts=info['ts'],pid=info['pid'],level=notice.level,
                severity=notice.severity, alarm_time=notice.when, source_name=notice.name,
                detail=notice.name+' · '+notice.location+' · '+desc,source='文件回放' if notice.replay else '实时',
                actions=actions, notify_preview=notice.text(with_image, hosted=hosted) if preview else None,
                can_notify=bool(group and info['image']), notify_group=group,
                notify_revision=notifications['revision'] if notifications else None,
                notify_robot=notifications.get('name') if notifications else None, notify_targets=targets,
                notify_recipient_type=notifications.get('recipient_type', 'group') if notifications else 'group',
                notify_image=with_image, notify_hosted=hosted,
                data=dict(cam_id=row['route'],run=row['run'],version=row['version']),
                evidence_state=info.get('evidence_state'), evidence_reason=info.get('evidence_reason'),
                picture=f"/api/route-image/{row['run']}/{info['image']}" if info['image'] else None))
        return out

    def saved_baselines(self, branch):
        """Read retained baseline metadata, never a cleared run's measurements or evidence."""
        check(branch in ('pole', 'marker'), '无效的分析类型')
        with connection(self.db) as db:
            rows = db.execute("""SELECT r.route,r.baseline,v.config,a.content,a.checksum
                FROM assets a JOIN runs r ON r.baseline=a.baseline
                JOIN routes v ON v.id=r.route AND v.version=r.version
                WHERE a.name='init_state.json' AND r.task=? AND r.id=(
                    SELECT x.id FROM runs x WHERE x.baseline=a.baseline ORDER BY x.started DESC,x.id DESC LIMIT 1)
                ORDER BY r.started DESC,r.id DESC""", (branch,)).fetchall()
            names = {}
            for baseline, name in db.execute('SELECT baseline,name FROM assets'):
                names.setdefault(baseline, set()).add(name)
        result = []
        for cid, key, cfg, content, checksum in rows:
            check(hashlib.sha256(content).hexdigest() == checksum, '基准状态校验失败')
            config = json.loads(cfg)
            result.append(dict(route=cid, name=config.get('name') or cid, location=config.get('location', ''),
                               key=key, files=names[key], state=json.loads(content)))
        return result

    def baseline_image(self, key, name):
        check(re.fullmatch('[a-f0-9]{64}', key) and (name in ('init_frame.jpg','init_original.png')
              or re.fullmatch(r'ecc_fixed_[a-zA-Z0-9_-]+[.]png', name)), '无效的基准图片')
        with connection(self.db) as db:
            row = db.execute('SELECT content,checksum FROM assets WHERE baseline=? AND name=?', (key,name)).fetchone()
        check(row and hashlib.sha256(row[0]).hexdigest() == row[1], '基准图片缺失或校验失败')
        return bytes(row[0])

    def image(self,rid,name):
        baseline_png = name == 'init_original.png' or re.fullmatch(r'ecc_fixed_[a-zA-Z0-9_-]+[.]png', name)
        check(re.fullmatch('[a-f0-9]{32}',rid) and (baseline_png or re.fullmatch(r'[a-zA-Z0-9_-]+[.]jpg',name)), '图片参数无效')
        with connection(self.db) as db:
            run=db.execute('SELECT route,task FROM runs WHERE id=? AND NOT EXISTS (SELECT 1 FROM cleared_runs WHERE id=runs.id)',(rid,)).fetchone()
        check(run,'记录不存在')
        root=self.home/rid/'output'
        folder = root/run['task']/run['route']
        if name == 'analysis.jpg':
            path = folder/name
        elif baseline_png or name in ('init_frame.jpg', lb.REFERENCE, lb.CURRENT):
            path = folder/'init'/name
        else:
            path = root/'evidence'/name
        check(path.resolve().is_relative_to(root) and path.is_file(),'图片尚未生成')
        return path.read_bytes()

    def uses_gateway_device(self, route, name):
        url = route['url']
        if url == '@configured':
            url = self.cameras.get(route['id'], {}).get('url', '')
        try:
            u = urlsplit(url)
            return (u.scheme in ('rtsp', 'rtsps') and u.port == 18554
                    and u.hostname in ('127.0.0.1', 'localhost', '::1')
                    and u.path.strip('/') in (name, name+'_avc', 'zzsub'+name, 'zzsub'+name+'_avc'))
        except ValueError:
            return False

    def save_task(self, data):
        """A reusable plan references a source, not an execution or frozen parameter snapshot."""
        cid, task, name = data.get('route'), data.get('task'), data.get('name', '')
        valid_id(cid)
        check(task in ('pole', 'marker'), '请选择有效的分析任务类型')
        check(isinstance(name, str) and len(name) <= 80 and all(c.isprintable() for c in name), '任务名称限 80 个可见字符')
        with connection(self.db) as db:
            db.lock_write('route:' + cid)
            self.require_current(db, cid)
            row = db.execute('SELECT version,config FROM routes WHERE id=? ORDER BY version DESC LIMIT 1', (cid,)).fetchone()
            check(row and type(data.get('version')) is int and row['version'] == data['version'], '数据源已更新，请刷新后重新选择')
            cfg = json.loads(row['config'])
            check(task == cfg['task'], '数据源与所选任务类型不匹配')
            check(cfg['enabled'], '数据源已停用')
            check(self.with_parameters(cfg, self.parameters(db)[1]) == cfg, '请先核对并保存统一基础参数')
            if task == 'pole':
                self.validate_calibration(cfg)
            check(not db.execute('SELECT 1 FROM analysis_tasks WHERE route=?', (cid,)).fetchone(),
                  '该数据源已有任务，请直接使用已保存的任务')
            item = dict(id=uuid.uuid4().hex, route=cid, task=task, name=name.strip())
            db.execute('INSERT INTO analysis_tasks(id,route,task,name,created) VALUES(?,?,?,?,?)',
                       (item['id'], cid, task, item['name'], time.time()))
        return item

    def remove_task(self, data):
        cid, tid = data.get('route'), data.get('id')
        valid_id(cid)
        valid_id(tid)
        with connection(self.db) as db:
            db.lock_write('route:' + cid)
            check(not db.execute("SELECT 1 FROM runs WHERE route=? AND status IN ('starting','running','stopping')",
                                 (cid,)).fetchone(), '请先停止该路分析并等待收尾')
            deleted = db.execute('DELETE FROM analysis_tasks WHERE id=? AND route=?', (tid, cid))
            check(deleted.rowcount == 1, '任务已变更，请刷新列表')
        return {'id': tid}

    def _prepare_initialization(self, items, report):
        # Stop exactly the runs confirmed in the browser. Never hold the gateway
        # lock or a transaction while waiting for the algorithm node to finish.
        ready, waiting = [], {}
        for item in items:
            tid = item['id']
            try:
                with self.gateway_lock:
                    with connection(self.db) as db:
                        plan = db.execute('SELECT route,task FROM analysis_tasks WHERE id=?', (tid,)).fetchone()
                        check(plan, '任务已移除，请刷新列表')
                        cid = plan['route']
                        source = db.execute('SELECT version,config FROM routes WHERE id=? ORDER BY version DESC LIMIT 1', (cid,)).fetchone()
                        check(source and source['version'] == item['version'], '数据源已更新，请刷新列表')
                        cfg = json.loads(source['config'])
                        check(cfg['enabled'] and cfg['task'] == plan['task'], '数据源已停用或任务类型已变更')
                        check(self.with_parameters(cfg, self.parameters(db)[1]) == cfg, '请先核对并保存统一基础参数')
                        if db.execute('SELECT 1 FROM runs WHERE request=?', (item['request'],)).fetchone():
                            report['skipped'].append(tid)
                            continue
                        run = db.execute('SELECT id,task,status FROM runs WHERE route=? AND ended IS NULL', (cid,)).fetchone()
                    check(cfg.get('expected_count'), '请先在数据源设置预期目标数量')
                    if not run:
                        ready.append(item)
                        continue
                    check(run['id'] == item.get('run') and run['task'] == plan['task'] and run['status'] != 'stopping',
                          '运行状态已变更，请刷新后再初始化')
                    self.stop(run['id'])
                    waiting[run['id']] = item
            except (ValueError, OSError, RuntimeError) as exc:
                report['failed'].append(dict(id=tid, error=str(exc) if isinstance(exc, ValueError) else '未能停止原任务'))
        deadline = time.monotonic() + 75
        while waiting:
            with connection(self.db) as db:
                active = {r[0] for r in db.execute('SELECT id FROM runs WHERE ended IS NULL')}
            for rid in waiting.keys() - active:
                ready.append(waiting.pop(rid))
            if not waiting or time.monotonic() >= deadline:
                break
            time.sleep(.5)
        for item in waiting.values():
            report['failed'].append(dict(id=item['id'], error='等待停止超时，未初始化，请核对运行状态'))
        return ready

    def run_tasks(self, items, starting, *, initialize=False):
        # Never infer the selection from the current catalogue: another tab may have added a task.
        check(isinstance(items, list) and items, '请选择已保存的任务')
        seen, requests = set(), set()
        for item in items:
            check(isinstance(item, dict), '任务格式错误')
            valid_id(item.get('id'))
            check(item['id'] not in seen, '任务重复，请刷新列表')
            seen.add(item['id'])
            if starting:
                valid_id(item.get('request'))
                check(item['request'] not in requests, '请求编号重复，请重新提交')
                requests.add(item['request'])
                check(not item.get('create_baseline'), '普通启动不能初始化底库')
                if initialize and item.get('run') is not None:
                    valid_id(item['run'])
                check(type(item.get('version')) is int, '请刷新数据源配置')
            else:
                valid_id(item.get('run'))
        report = dict(submitted=[], skipped=[], failed=[], requires_baseline=[])
        if initialize:
            check(not getattr(self.manager, 'busy', lambda: False)(), '网关正在变更，请稍后再初始化')
            if self.split_node:
                from utils.algorithm_node import read_health
                check(read_health(self.home, self.destination)['online'], '算法服务未就绪，未停止原任务')
            items = self._prepare_initialization(items, report)
        for item in items:
            tid = item['id']
            try:
                with self.gateway_lock:
                    with connection(self.db) as db:
                        plan = db.execute('SELECT route,task FROM analysis_tasks WHERE id=?', (tid,)).fetchone()
                        check(plan, '任务已移除，请刷新列表')
                        run = db.execute("""SELECT id,status,task FROM runs WHERE route=?
                            AND status IN ('starting','running','stopping')""", (plan['route'],)).fetchone()
                    if starting:
                        if run:
                            report['skipped'].append(tid)
                            continue
                        check(not getattr(self.manager, 'busy', lambda: False)(), '网关正在变更，请稍后再启动分析')
                        result = self.start(plan['route'], item['version'], item['request'], initialize, task=plan['task'])
                        if result.get('requires_baseline'):
                            report['requires_baseline'].append(tid)
                            continue
                    else:
                        # A delayed stop from a stale tab must never stop a replacement run.
                        if not run or run['id'] != item['run'] or run['task'] != plan['task'] or run['status'] == 'stopping':
                            report['skipped'].append(tid)
                            continue
                        self.stop(run['id'])
                    report['submitted'].append(tid)
            except ValueError as exc:
                report['failed'].append(dict(id=tid, error=str(exc)[:180]))
            except (OSError, RuntimeError):
                report['failed'].append(dict(id=tid, error='操作未确认，请刷新核对运行状态和服务日志'))
        return report

    def batch_videos(self, action, task=None):
        starting = action == 'start-videos'
        with self.gateway_lock:
            with connection(self.db) as db:
                active = db.execute("""SELECT r.id,r.route,r.status,r.task,v.config FROM runs r
                    JOIN routes v ON v.id=r.route AND v.version=r.version
                    WHERE r.status IN ('starting','running','stopping') ORDER BY r.route""").fetchall()
                if starting:
                    rows = self.published(db)
            report = dict(submitted=[], skipped=[], failed=[])
            if starting:
                busy = {r['route'] for r in active}
                for row in rows:
                    cfg = json.loads(row['config'])
                    if (task and cfg['task'] != task) or alarm_actions.live(row['config']):
                        continue
                    cid = row['id']
                    if not cfg['enabled'] or cid in busy:
                        report['skipped'].append(cid)
                        continue
                    try:
                        result = self.dispatch('start', dict(id=cid, version=row['version'], request=uuid.uuid4().hex, task=cfg['task']))
                        check('id' in result, '没有匹配的底库，请保存任务后点击「初始化底库并重启分析」')
                    except ValueError as exc:
                        report['failed'].append(dict(id=cid, error=str(exc)[:180]))
                    except (OSError, RuntimeError):
                        report['failed'].append(dict(id=cid, error='未能启动，请检查服务、视频和本地存储'))
                    else:
                        report['submitted'].append(cid)
            else:
                for row in active:
                    if (task and row['task'] != task) or alarm_actions.live(row['config']):
                        continue
                    cid = row['route']
                    if row['status'] == 'stopping':
                        report['skipped'].append(cid)
                        continue
                    try:
                        self.stop(row['id'])
                    except ValueError as exc:
                        report['failed'].append(dict(id=cid, error=str(exc)[:180]))
                    except (OSError, RuntimeError):
                        report['failed'].append(dict(id=cid, error='未能停止，请检查服务和本地存储'))
                    else:
                        report['submitted'].append(cid)
            return report

    def dispatch(self,action,data):
        if action == 'overview-trends':
            return self.overview.read(data.get('recent', False), data.get('known'))
        if action in ('save-task', 'remove-task'):
            with self.gateway_lock:
                return self.save_task(data) if action == 'save-task' else self.remove_task(data)
        if action == 'initialize-tasks':
            check(data.get('confirmed') is True, '请确认初始化底库并重启分析')
            return self.run_tasks(data.get('items'), True, initialize=True)
        if action in ('start-tasks', 'stop-tasks'):
            return self.run_tasks(data.get('items'), action == 'start-tasks')
        if action in ('start', 'start-videos', 'stop-videos') and 'task' in data:
            check(data['task'] in ('pole', 'marker'), '请选择有效的分析任务类型')
        if action in ('start-videos', 'stop-videos'):
            return self.batch_videos(action, data.get('task'))
        if action in ('notification-settings', 'notification-save', 'notification-test', 'notification-delete', 'notification-edit'):
            return dingtalk_notify.dispatch(self, action, data)
        if action == 'clear-all-runs':
            return self._clear_runs(None, data.get('confirmed'))
        if action == 'clear-run':
            return self.clear_run(data.get('id'), data.get('confirmed'))
        if action == 'alarm-action':
            return alarm_actions.act(self, data)
        if action=='preview':
            return media_gateway.preview(data['camera'],data.get('compatible',False),data.get('sub',False))
        if action in ('cameras', 'camera-change'):
            check(self.manager is not None, '未启用摄像头管理，请正常启动 Windows 看板')
            if action == 'cameras':
                return self.manager.snapshot()
            with self.gateway_lock:
                with connection(self.db) as db:
                    active = db.execute("SELECT 1 FROM runs WHERE status IN ('starting','running','stopping') LIMIT 1").fetchone()
                    check(not active, '变更会重启网关，请先停止分析并等待收尾')
                    if data.get('action') == 'delete':
                        name = data.get('id')
                        check(isinstance(name, str) and media_gateway.ALIAS.fullmatch(name), '设备编号不正确')
                        check(not any(self.uses_gateway_device(json.loads(r['config']), name)
                                      for r in self.published(db)),
                              '已有发布路线引用此设备，请先切换来源或移除对应路线')
                # Labels also identify registered connections before a source is saved or after removal.
                label = data.get('name') if data.get('action') == 'add' else None
                if label is not None:
                    check(isinstance(label, str) and label.strip() and len(label) <= 160, '请填写有效的显示名称')
                result = self.manager.change(data)
                if data.get('action') == 'delete' or label:
                    with connection(self.db) as db:
                        if label:
                            self.save_camera_label(db, data['id'], label.strip())
                        else:
                            db.execute('DELETE FROM camera_labels WHERE alias=?', (data['id'],))
                return result
        if action=='list': return self.catalogue()
        if action=='status': return self.status()
        if action=='test': return self.probe(data['config'])
        if action == 'save-parameters':
            with self.gateway_lock:
                return self.save_parameters(data)
        if action in ('start', 'publish', 'archive'):
            with self.gateway_lock:
                if action == 'archive':
                    return self.archive(data['id'], data['version'])
                check(not getattr(self.manager, 'busy', lambda: False)(),
                      '网关正在变更，请稍后再发布或启动分析')
                if action == 'publish':
                    return self.publish(data['config'],data['version'])
                check(not data.get('create_baseline'), '普通启动不能初始化底库')
                return self.start(data['id'],data['version'],data['request'],False,task=data.get('task'))
        if action=='stop': return self.stop(data['id'])
        raise ValueError('未知操作')


def managed_run(path, run):
    """The durable owner is the assigned worker, never a browser or dashboard thread."""
    folder=Path(path).resolve().parent
    rid=folder.name
    db_path=folder.parent/'monitoring.sqlite3'
    target = os.environ.get('PV_MANAGED_NODE_TARGET')
    with connection(db_path, require_postgres=bool(target)) as db:
        db.lock_write('claim:' + rid)
        row=db.execute('SELECT * FROM runs WHERE id=?' + (' FOR UPDATE' if db.postgres else ''),(rid,)).fetchone()
        check(row and row['status'] in ('starting','stopping') and not row['pid'],'无效的后台任务')
        if target:
            check(db.execute("""SELECT 1 FROM node_commands WHERE run=? AND target=?
                      AND action='start' AND phase='accepted'""", (rid, target)).fetchone(),
                  '启动指令未提交，拒绝运行算法')
        db.execute("UPDATE runs SET pid=?,status=CASE WHEN status='starting' THEN 'running' ELSE status END WHERE id=?",(os.getpid(),rid))
        if target:
            db.execute("UPDATE node_commands SET phase='started' WHERE run=? AND action='start' AND target=?",
                       (rid, target))
    state = 'failed'
    try:
        code = 0 if (folder / 'STOP').exists() else run(str(path))
        if not code:
            state = 'stopped' if (folder / 'STOP').exists() else 'completed'
        return code
    finally:
        ended = time.time()
        if db.postgres:
            from utils.upload_queue import enqueue, recover
            enqueue(folder, 'finish', [state, ended])
            recover(folder)
        else:
            with connection(db_path) as local:
                finish_run(local, folder, state, ended)


def _complete_baseline(folder, init, row):
    """Validate a generation with the same loader used on the next restart."""
    try:
        if not (init / 'init_frame.jpg').stat().st_size:
            return False
        raw = (init / 'init_state.json').read_bytes()
        if row['note'] == '首次建库':  # A pre-upgrade run finishing under its original policy.
            targets = json.loads(raw)['targets']
            return bool(targets) and all(t.get('baseline') for t in targets)
        cfg = read_config(folder / 'config.yaml')
        targets = lb.saved_targets(raw, row['route'], row['task'], cfg['pole']['measurement']['mode'])
        expected = (cfg.get('cameras') or [{}])[0].get('expected_count')
        if expected is not None and len(targets) != expected:
            return False
        if row['task'] == 'marker':
            from marker_subpixel_tracker.continuous_localization import ContinuousLocalizer
            localizer = ContinuousLocalizer(cfg['marker']['localization'].get('ecc', {}))
            if localizer.enabled:
                localizer.attach_init(init, row['route'])
                return set(localizer.fixed_entries) == {t['pid'] for t in targets}
        return True
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, yaml.YAMLError):
        return False


def finish_run(db, folder, state, ended):
    rid = folder.name
    row = db.execute('SELECT * FROM runs WHERE id=?', (rid,)).fetchone()
    if row['ended'] is not None:
        return
    review = lb.read_report(folder)
    note = review.get('detail') if review.get('phase') in ('blocked','disconnected') else '分析进程异常，请查看本机运行日志'
    # A gated disconnect can still leave a valid first baseline collected before the loss.
    if state != 'failed' or review.get('phase') == 'disconnected':
        init = folder / 'output' / row['task'] / row['route'] / 'init'
        note = row['note']
        count=db.execute("SELECT COUNT(*) FROM results WHERE run=? AND kind IN ('measurement','displacement')",(rid,)).fetchone()[0]
        if not count:
            note='本次未产生测量数据'
        elif row['note'] in ('手动初始化底库', '首次建库'):
            # The old generation remains usable if the new one never becomes complete.
            if _complete_baseline(folder, init, row):
                for f in init.iterdir():
                    if f.is_file() and f.name != lb.CURRENT and f.suffix in ('.json','.jpg','.png','.npy'):
                        raw=f.read_bytes()
                        db.execute('INSERT INTO assets VALUES(?,?,?,?)',(row['baseline'],f.name,raw,hashlib.sha256(raw).hexdigest()))
                db.execute('UPDATE baseline_versions SET active=0 WHERE active=1 AND signature=(SELECT signature FROM baseline_versions WHERE baseline=?)', (row['baseline'],))
                db.execute('UPDATE baseline_versions SET active=1 WHERE baseline=?', (row['baseline'],))
                note='基准已入库'
            else:
                note='基准或模板不完整，未更新底库'
    if review.get('phase') in ('blocked','disconnected') or (review.get('phase') == 'ready' and row['note'] == '等待实时基准复核' and state != 'failed'):
        note = review['detail'] + ('；基准已入库' if note == '基准已入库' else '')
    db.execute('UPDATE runs SET status=?,note=?,ended=? WHERE id=?', (state, note, ended, rid))
