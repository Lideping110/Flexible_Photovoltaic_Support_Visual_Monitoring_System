"""Local single-station route catalogue. Only trusted server paths enter an analysis job."""
import base64
import copy
import hashlib
import json
import math
import os
import re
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

from utils.cable_force import load_force_config
from utils.config import _merge_defaults, _validate_cameras, camera_undistort
from utils.managed_db import connection
from utils.run_history import RunHistory
from utils import live_baseline as lb
from utils import node_dispatch, alarm_actions, dingtalk_notify

ROOT = Path(__file__).resolve().parent
ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}')
ACTIVE = ('starting', 'running', 'stopping')


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))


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
CREATE TABLE IF NOT EXISTS routes(id TEXT, version INTEGER, config TEXT NOT NULL, created REAL,
 PRIMARY KEY(id,version));
CREATE TABLE IF NOT EXISTS sources(md5 TEXT, original TEXT, identity TEXT,
 PRIMARY KEY(md5,original,identity));
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, route TEXT, version INTEGER, task TEXT,
 status TEXT, started REAL, ended REAL, pid INTEGER, note TEXT, baseline TEXT, request TEXT UNIQUE);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON runs(route) WHERE status IN ('starting','running','stopping');
CREATE TABLE IF NOT EXISTS results(id INTEGER PRIMARY KEY, run TEXT, kind TEXT, ts REAL, payload TEXT);
CREATE INDEX IF NOT EXISTS result_lookup ON results(run,kind,id);
CREATE INDEX IF NOT EXISTS result_time ON results(run,kind,ts,id);
CREATE TABLE IF NOT EXISTS assets(baseline TEXT, name TEXT, content BLOB, checksum TEXT,
 PRIMARY KEY(baseline,name));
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
        self.mqtt_client = None
        self.mqtt_results = False
        self.home = Path(state or ROOT / 'local_state' / 'monitoring').resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.db = self.home / 'monitoring.sqlite3'
        self.history = RunHistory(self.db)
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
            for cam in self.cameras.values():
                valid_id(cam['id'])
                db.execute('INSERT INTO routes VALUES(?,1,?,?) ON CONFLICT(id,version) DO NOTHING',
                           (cam['id'], dump(self.template(cam)), time.time()))

    def template(self, cam=None):
        cam = cam or {}
        cid = cam.get('id', '')
        url = str(cam.get('url', ''))
        # RTSP URLs in the original server config stay server-side, including credentials.
        if '://' in url:
            url = '@configured'
        task = cam.get('task', 'pole')
        m = self.base['models']['pole_seg' if task == 'pole' else 'marker_det']
        return copy.deepcopy(dict(id=cid, name=cid, enabled=cam.get('enabled', True), task=task,
            url=url, device_id='', view='default', live_roi=None, source_fps=cam.get('source_fps'),
            width=None, height=None, construction_temperature_c=None, construction_note='',
            use_construction=False, confidence=m.get('confidence', 0.25),
            undistort=task == 'pole' and camera_undistort(cam, self.pole['measurement']['mode']),
            calibration=cam.get('calibration') or {'K': [[None,0,None],[0,None,None],[0,0,1]],
                'dist': [0,0,0,0,0], 'R': [[1,0,0],[0,1,0],[0,0,1]], 't': [0,0,0]},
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
                check(camera in media_gateway.registry()['cameras'], '请选择已登记的网关主码流')
                check(data['device_id'] == camera, '设备号必须与网关登记的编号一致')
            return url
        check(url in self.files(), '仅可选择服务器视频清单中的文件')
        return str(ROOT / url)

    def validate(self, d):
        check(isinstance(d, dict) and d.keys() == self.template().keys(), '路线参数不完整，请刷新')
        valid_id(d['id'])
        for key in ('name','construction_note','device_id','view'):
            check(isinstance(d[key], str) and len(d[key]) <= 160, '名称或备注格式错误')
        check(d['name'].strip() and d['view'].strip(), '请填写路线名称和视角')
        for key in ('enabled','undistort','force_enabled','use_construction'):
            check(type(d[key]) is bool, '启用选项格式错误')
        url = self.source(d)
        roi = d['live_roi']
        if roi is not None:
            check(isinstance(roi, list) and len(roi) == 4 and all(type(x) is int for x in roi), '固定背景区域需要四个整数像素参数')
            x, y, w, h = roi
            check(0 <= x <= 16384 and 0 <= y <= 16384 and 96 <= w <= 2048 and 96 <= h <= 2048,
                  '固定背景区域宽高须为 96–2048 像素，起点不得为负')
        check(d['task'] in ('pole','marker'), '请选择分析任务')
        number(d['confidence'], '置信度', 0.001, 1)
        if d['source_fps'] is not None:
            number(d['source_fps'], '源帧率', 0.01, 500)
        if d['construction_temperature_c'] is not None:
            number(d['construction_temperature_c'], '施工温度', -90, 100)
        if d['use_construction']:
            check(d['construction_temperature_c'] is not None and d['construction_note'].strip(), '使用施工温度时必须有数值及来源')
        if d['width'] is not None or d['height'] is not None:
            for k in ('width','height'):
                number(d[k], '标定尺寸', 1, 32768, True)
        validate_tree(d['pole'], self.pole, 'pole')
        validate_tree(d['marker'], self.marker, 'marker')
        validate_tree(d['static'], self.static, 'static')
        check(isinstance(d['spans'],list) and 1 <= len(d['spans']) <= 64, '请配置 1–64 个跨')
        for span in d['spans']:
            check(set(span) == {'id','low','high','L_m'}, '跨参数格式错误')
            for k in ('id','low','high'):
                valid_id(span[k])
            number(span['L_m'],'跨长',0.01,10000)
        if d['task'] == 'pole':
            p, cal = d['pole'], d['calibration']
            check(isinstance(cal,dict) and set(cal) <= {'K','dist','R','t'}, '标定字段错误')
            number(p['sample_fps'], '采样帧率', 0.01, 240)
            number(p['measurement']['ransac_iterations'],'迭代次数',1,10000,True)
            for k in ('frames','relative_frames'):
                number(p['baseline'][k], '基准帧数', 1, 10000, True)
            number(p['filter']['alpha'], '滤波系数', 0, 1)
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
                R = np.asarray(cal['R'], dtype=float)
                check(R.shape==(3,3) and np.allclose(R.T@R,np.eye(3),atol=1e-4) and np.linalg.det(R)>0, 'R 应为有效旋转矩阵')
                check(len(cal['t'])==3 and all(type(x) in (int,float) and math.isfinite(x) for x in cal['t']), '外参 t 无效')
        else:
            check(not d['undistort'], '支架任务不支持整帧去畸变')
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
        _validate_cameras({'cameras':[self.camera(d,url)]})
        dump(d)
        return url

    def camera(self,d,url):
        cam = dict(id=d['id'], enabled=True, url=url, task=d['task'], undistort=d['undistort'])
        if d['task']=='pole':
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

    def probe(self,d, preview=True):
        import cv2
        url=self.source(d)
        cap=cv2.VideoCapture(url,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,6000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,6000])
        try:
            ok,frame=cap.read()
            check(ok and frame is not None,'无法读取视频首帧，请检查文件、网络或相机配置')
            fps=cap.get(cv2.CAP_PROP_FPS)
            code=int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xffffffff
            codec=code.to_bytes(4,'little').decode('ascii','ignore').strip('\0 ')
            result=dict(codec=codec if codec and codec.isprintable() else '未知',width=frame.shape[1],height=frame.shape[0],fps=round(fps,4) if math.isfinite(fps) else 0)
            if preview:
                def image(a):
                    w=min(720,a.shape[1]); small=cv2.resize(a,(w,round(w*a.shape[0]/a.shape[1])))
                    return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',small)[1]).decode()
                result['image']=image(frame)
                if d['task']=='pole' and d['undistort'] and None not in sum(d['calibration']['K'],[]):
                    import numpy as np
                    self.validate(d)
                    cal=d['calibration']
                    result['corrected']=image(cv2.undistort(frame,np.array(cal['K'],float),np.array(cal['dist'],float)))
            return result
        finally:
            cap.release()

    def catalogue(self):
        with connection(self.db) as db:
            rows=db.execute('SELECT id,version,config FROM routes r WHERE version=(SELECT MAX(version) FROM routes WHERE id=r.id) ORDER BY id').fetchall()
            return {'routes':[dict(version=r['version'],config=dict({'live_roi': None}, **json.loads(r['config']))) for r in rows],
                    'template':self.template(),'files':self.files(),
                    'gateways':[dict(id=c,url=media_gateway.RTSP+c) for c in media_gateway.registry()['cameras']]}

    def publish(self,d,version):
        self.validate(d)
        if d['enabled']:
            info=self.probe(d,False)
            check(not d['width'] or (d['width'],d['height'])==(info['width'],info['height']),
                  '画面与登记尺寸不一致，请核实标定分辨率')
            check(d['source_fps'] or info['fps']>0,'视频没有可信帧率，请填写源帧率')
            if d['live_roi'] is not None:
                x,y,w,h=d['live_roi']
                check(x+w<=info['width'] and y+h<=info['height'], '固定背景区域超出实际画面')
        with connection(self.db) as db:
            db.lock_write('route:' + d['id'])
            last=db.execute('SELECT version,config FROM routes WHERE id=? ORDER BY version DESC LIMIT 1',(d['id'],)).fetchone()
            check((last['version'] if last else 0)==version, '路线已更新或编号已存在，请刷新')
            if not last or dump(d)!=last['config']:
                version+=1
                db.execute('INSERT INTO routes VALUES(?,?,?,?)',(d['id'],version,dump(d),time.time()))
        return {'version':version}

    def start(self,cid,version,request,create_baseline=False):
        valid_id(cid)
        valid_id(request)
        with connection(self.db) as db:
            existing=db.execute('SELECT id FROM runs WHERE request=? AND route=? AND version=?',(request,cid,version)).fetchone()
            if existing:
                return dict(existing)
            row=db.execute('SELECT * FROM routes WHERE id=? ORDER BY version DESC LIMIT 1',(cid,)).fetchone()
            check(row and row['version']==version,'请刷新并选择已发布的最新版本')
            d=dict({'live_roi': None}, **json.loads(row['config']))
            check(d['enabled'],'停用路线无法启动')
        url=self.validate(d)
        info=self.probe(d,False)
        check(not d['width'] or (d['width'],d['height'])==(info['width'],info['height']), '实际分辨率与登记不符')
        live='://' in url
        if live:
            roi=d['live_roi']
            check(roi is not None, '请先在路线设置中选定固定背景区域并发布')
            check(roi[0]+roi[2] <= info['width'] and roi[1]+roi[3] <= info['height'], '固定背景区域超出实际画面')
            measurement_roi=lb.measurement_roi(roi, d['calibration']) if d['task']=='pole' and d['undistort'] else roi
            original=d['device_id'] or cid
            identity=original
        else:
            original=Path(url).name
            with open(url,'rb') as f:
                identity=hashlib.file_digest(f,'sha256').hexdigest()
        key=hashlib.md5(original.encode(),usedforsecurity=False).hexdigest()
        signature=[cid,identity,d['view'],d['task'],info['width'],info['height'],d['undistort']]
        if d['task']=='pole':
            signature.extend([d['calibration'],d['pole']['measurement'],d['pole']['baseline']])
        else:
            signature.extend([d['marker']['calibration'],d['marker']['localization'],d['spans'],d['static'],
                              d['construction_temperature_c'] if d['use_construction'] else None])
        baseline=hashlib.sha256(dump(signature).encode()).hexdigest()
        rid=uuid.uuid4().hex
        folder=self.home/rid
        cfg=copy.deepcopy(self.base)
        cfg['cameras']=[self.camera(d,d['url'] if live else url)]
        cfg['pole'],cfg['marker']=d['pole'],dict(d['marker'])
        cfg['models']['pole_seg' if d['task']=='pole' else 'marker_det']['confidence']=d['confidence']
        cfg['runtime'].update(output_dir=str(folder/'output'),display=False,managed_run=rid)
        cfg.pop('dashboard',None)
        with connection(self.db) as db:
            db.lock_write('route:' + cid)
            existing=db.execute('SELECT id FROM runs WHERE request=? AND route=? AND version=?',(request,cid,version)).fetchone()
            if existing:
                return dict(existing)
            check(db.execute('SELECT MAX(version) FROM routes WHERE id=?',(cid,)).fetchone()[0]==version,'路线已更新')
            other=db.execute("SELECT * FROM runs WHERE route=? AND status IN ('starting','running','stopping')",(cid,)).fetchone()
            if other:
                check(other['version']==version and other['status']!='stopping','请先停止旧任务并等待收尾')
                return {'id':other['id']}
            if self.split_node:
                from utils.algorithm_node import read_health
                check(self.mqtt_online(), '看板未连接 MQTT，请检查 Broker 后重试')
                check(read_health(self.home, self.destination)['online'],
                      '算法服务未连接 MQTT，请在 NSSM 中启动服务并检查 Broker 后重试')
            db.execute('INSERT INTO sources VALUES(?,?,?) ON CONFLICT(md5,original,identity) DO NOTHING',(key,original,identity))
            assets=db.execute('SELECT * FROM assets WHERE baseline=?',(baseline,)).fetchall()
            for a in assets:
                name = a['name']
                check(Path(name).name == name and hashlib.sha256(a['content']).hexdigest() == a['checksum'],
                      '基准文件损坏，禁止启动')
            if live:
                if assets:
                    files = {a['name']: a['content'] for a in assets}
                    check(lb.REFERENCE in files and 'init_state.json' in files,
                          '历史基准缺少无标注原图或状态，禁止沿用。请人工核实，确需重建时使用新视角编号')
                    targets = lb.saved_targets(files['init_state.json'], cid, d['task'], d['pole']['measurement']['mode'])
                    lb.check_roi_targets(measurement_roi, targets)
                else:
                    history = db.execute('''SELECT DISTINCT v.config FROM runs r JOIN routes v
                        ON v.id=r.route AND v.version=r.version WHERE r.route=? AND r.task=?
                        AND (r.note LIKE '%基准已入库' OR
                             EXISTS (SELECT 1 FROM assets a WHERE a.baseline=r.baseline))''', (cid,d['task'])).fetchall()
                    check(not any(old.get('view') == d['view'] and (old.get('url') == '@configured' or '://' in old.get('url',''))
                                  for old in (json.loads(row['config']) for row in history)),
                          '同一视角已有不兼容的实时基准，禁止自动重置零点；恢复原配置或经核实后使用新视角')
                    if create_baseline is not True:
                        return {'requires_baseline': True}
                cfg['runtime']['capture']['live_baseline'] = dict(restore=bool(assets), roi=roi, size=[info['width'],info['height']], measurement_roi=measurement_roi)
                cfg['runtime']['init']['persist'] = True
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
                       (rid,cid,version,d['task'],'starting',time.time(),None,None,'等待实时基准复核' if live and assets else '已载入基准' if assets else '首次建库',baseline,request))
            if self.destination:
                if self.mqtt_results:
                    (folder / 'mqtt-results').touch()
                node_dispatch.enqueue(db, self.destination, rid, version, 'start', split=self.split_node)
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
                   PV_MANAGED_MQTT_TARGET=self.destination if self.split_node else '')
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
                if start and self.destination == start['target']:
                    node_dispatch.enqueue(db, self.destination, rid, row['version'], 'stop', split=self.split_node)
                if self.split_node and start:
                    check(self.destination == start['target'], '算法节点配置已改变，禁止向错误节点发送停止命令')
                    db.execute("UPDATE runs SET status='stopping' WHERE id=? AND ended IS NULL", (rid,))
                    return {'id':rid}
            # A local stop remains effective even if the broker is down.
            if row['status'] in ACTIVE:
                (self.home/row['id']/'STOP').touch()
                db.execute("UPDATE runs SET status='stopping' WHERE id=? AND ended IS NULL",(rid,))
        return {'id':rid}

    def mqtt_online(self):
        return bool(self.mqtt_client and self.mqtt_client.is_connected() and self.mqtt_client.control_ready.is_set())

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
            result['mqtt_dashboard_online'] = self.mqtt_online()
        result.update(queued=queued, last_backup=backup[1].timestamp() if backup else None)
        return result

    def _status(self):
        with connection(self.db, require_postgres=self.postgres) as db:
            rows=db.execute('''SELECT * FROM runs WHERE ended IS NULL OR id IN
                (SELECT id FROM runs ORDER BY started DESC LIMIT 20) ORDER BY started DESC''').fetchall()
            out=[]
            for r in rows:
                item=dict(r)
                review=lb.read_report(self.home/r['id'])
                if review:
                    item['baseline_review']=review
                    item['note']=review['detail'] if r['ended'] is None else item['note']
                    init=self.home/r['id']/'output'/r['task']/r['route']/'init'
                    item['review_images']={key:f"/api/route-image/{r['id']}/{name}" for key,name in [('reference',lb.REFERENCE),('current',lb.CURRENT)] if (init/name).is_file()}
                if self.split_node and r['ended'] is None:
                    stop = db.execute("SELECT phase FROM node_commands WHERE run=? AND action='stop'", (r['id'],)).fetchone()
                    item['stop_pending'] = bool(stop and stop['phase'] == 'pending')
                    if stop and stop['phase'] == 'expired':
                        item['note'] = '停止指令未送达；恢复 MQTT 后请重试'
                item['counts']={a:b for a,b in db.execute('SELECT kind,COUNT(*) FROM results WHERE run=? GROUP BY kind',(r['id'],))}
                item['pending_alarms']=db.execute('SELECT COUNT(*) FROM managed_alarm_jobs WHERE run=? AND processed_at IS NULL',(r['id'],)).fetchone()[0]
                item['alarms']=[json.loads(a[0]) for a in db.execute("SELECT payload FROM results WHERE run=? AND kind='alarm' ORDER BY id DESC LIMIT 30",(r['id'],))]
                out.append(item)
            return {'runs':out, 'database': 'postgresql' if db.postgres else 'sqlite'}

    def latest(self):
        with connection(self.db) as db:
            return {r['route']:dict(r,config=json.loads(r['config']),
                                    snapshot=json.loads(r['snapshot']) if r['snapshot'] is not None else None)
                    for r in db.execute("""
                SELECT r.*,v.config,s.payload snapshot FROM runs r
                JOIN routes v ON v.id=r.route AND v.version=r.version
                LEFT JOIN current_snapshots s ON s.run=r.id
                WHERE NOT EXISTS (SELECT 1 FROM runs newer WHERE newer.route=r.route
                AND (newer.started>r.started OR (newer.started=r.started AND newer.id>r.id)))""")}

    def records(self):
        with connection(self.db) as db:
            rows=db.execute("""SELECT a.id,a.run,a.payload,r.route,r.task,r.version,v.config,
                (SELECT MAX(version) FROM routes WHERE id=r.route) AS latest_version
                FROM results a JOIN runs r ON r.id=a.run JOIN routes v ON v.id=r.route AND v.version=r.version
                WHERE a.kind='alarm' ORDER BY a.id DESC LIMIT 500""").fetchall()
            history = {}
            if rows:
                ids = [r['id'] for r in rows]
                params = ','.join('?' for _ in ids)
                for item in db.execute(f'SELECT * FROM alarm_actions WHERE alarm_id IN ({params}) ORDER BY at', ids):
                    history.setdefault(item['alarm_id'], {})[item['action']] = dict(item)
        notifications = dingtalk_notify.current(self.home) if rows else None
        out=[]
        for row in reversed(rows):
            info=json.loads(row['payload'])
            hits=info['hits']
            kind='pole' if row['task']=='pole' else ('vibration' if len(hits)>1 else hits[0]['metric'].split('_')[0])
            unit='°' if kind=='pole' else ' mm'
            desc='；'.join(f"{h['label']} {h['value']:.2f}{unit}（阈值 {h['limit']}{unit}）" for h in hits)
            if info['t0'] is not None:
                desc+=f" · 窗口 {info['t0']:g}–{info['t1']:g} s，图片为窗内代表帧"
            group, binding = alarm_actions.destination(notifications, row)
            out.append(dict(id='run-'+str(row['id']),type=kind,ts=info['ts'],pid=info['pid'],level=1,
                detail=row['route']+' · '+desc,source='实时' if alarm_actions.live(row['config']) else '文件回放',
                actions=history.get(row['id'], {}),
                can_notify=bool(group and info['image']), notify_group=group,
                notify_revision=binding['revision'] if binding else None,
                notify_image=bool(binding and notifications.get('image_origin')),
                data=dict(cam_id=row['route'],run=row['run'],version=row['version']),
                evidence_state=info.get('evidence_state'), evidence_reason=info.get('evidence_reason'),
                picture=f"/api/route-image/{row['run']}/{info['image']}" if info['image'] else None))
        return out

    def image(self,rid,name):
        check(re.fullmatch('[a-f0-9]{32}',rid) and re.fullmatch(r'[a-zA-Z0-9_-]+[.]jpg',name), '图片参数无效')
        with connection(self.db) as db:
            run=db.execute('SELECT route,task FROM runs WHERE id=?',(rid,)).fetchone()
        check(run,'记录不存在')
        root=self.home/rid/'output'
        path=root/run['task']/run['route']/'init'/name if name in ('init_frame.jpg', lb.REFERENCE, lb.CURRENT) else root/'evidence'/name
        check(path.resolve().is_relative_to(root) and path.is_file(),'图片尚未生成')
        return path.read_bytes()

    def dispatch(self,action,data):
        if action in ('notification-settings', 'notification-save', 'notification-test'):
            return dingtalk_notify.dispatch(self, action, data)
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
                    target = media_gateway.RTSP + data['id']
                    check(not any(r['config']['url'] == target for r in self.catalogue()['routes']),
                          '已有发布路线引用此设备，请先将路线切换到其他来源')
                return self.manager.change(data)
        if action=='list': return self.catalogue()
        if action=='status': return self.status()
        if action=='test': return self.probe(data['config'])
        if action in ('start', 'publish'):
            with self.gateway_lock:
                if action == 'publish':
                    return self.publish(data['config'],data['version'])
                return self.start(data['id'],data['version'],data['request'],data.get('create_baseline',False))
        if action=='stop': return self.stop(data['id'])
        raise ValueError('未知操作')


def managed_run(path, run):
    """The durable owner is main.py, not a browser tab or dashboard request thread."""
    folder=Path(path).resolve().parent
    rid=folder.name
    db_path=folder.parent/'monitoring.sqlite3'
    target = os.environ.get('PV_MANAGED_MQTT_TARGET')
    with connection(db_path, require_postgres=bool(target)) as db:
        db.lock_write('claim:' + rid)
        row=db.execute('SELECT * FROM runs WHERE id=?' + (' FOR UPDATE' if db.postgres else ''),(rid,)).fetchone()
        check(row and row['status'] in ('starting','stopping') and not row['pid'],'无效的后台任务')
        if target:
            check(db.execute("""SELECT 1 FROM node_commands WHERE run=? AND target=?
                      AND action='start' AND phase='accepted'""", (rid, target)).fetchone(),
                  '启动指令未提交，拒绝运行算法')
        db.execute("UPDATE runs SET pid=?,status=CASE WHEN status='starting' THEN 'running' ELSE status END WHERE id=?",(os.getpid(),rid))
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
        elif (init/'init_state.json').is_file() and (init/'init_frame.jpg').is_file():
            raw_state=(init/'init_state.json').read_bytes()
            targets=json.loads(raw_state)['targets']
            complete=bool(targets and all(t.get('baseline') for t in targets))
            if review and row['note']=='首次建库':
                try:
                    lb.saved_targets(raw_state, row['route'], row['task'])
                    complete=complete and (init/lb.REFERENCE).is_file()
                except ValueError:
                    complete=False
            if complete and row['note']=='首次建库':
                for f in init.iterdir():
                    if f.is_file() and f.name != lb.CURRENT and f.suffix in ('.json','.jpg','.png','.npy'):
                        raw=f.read_bytes()
                        db.execute('INSERT INTO assets VALUES(?,?,?,?)',(row['baseline'],f.name,raw,hashlib.sha256(raw).hexdigest()))
                note='基准已入库'
            elif row['note']=='首次建库':
                note='目标基准未齐，未发布'
    if review.get('phase') in ('blocked','disconnected') or (review.get('phase') == 'ready' and row['note'] == '等待实时基准复核' and state != 'failed'):
        note = review['detail'] + ('；基准已入库' if note == '基准已入库' else '')
    db.execute('UPDATE runs SET status=?,note=?,ended=? WHERE id=?', (state, note, ended, rid))
