"""Managed alarms: audited manual actions, no automatic external sends."""
import json
import re
import time

from .managed_db import connection
from .run_selection import visible_runs, alarm_run_join
from . import alarm_message, dingtalk_images, dingtalk_notify

SCHEMA = '''
CREATE TABLE IF NOT EXISTS alarm_actions(
    alarm_id BIGINT NOT NULL REFERENCES results(id), action TEXT NOT NULL,
    actor TEXT NOT NULL, at REAL NOT NULL, note TEXT NOT NULL,
    PRIMARY KEY(alarm_id,action)
);
'''


def live(config):
    url = (json.loads(config) if isinstance(config, str) else config).get('url') or ''
    return url == '@configured' or url.startswith(('rtsp://', 'rtsps://'))


def notice_for(row, info):
    cfg = json.loads(row['config'])
    return alarm_message.build(row['task'], row['route'], cfg, info, row['processed_at'],
                               replay=not live(cfg))


def act(service, data):
    if not all(isinstance(data.get(k), str) for k in ('id', 'run', 'action')) or not isinstance(data.get('note', ''), str):
        raise ValueError('无效的处置参数')
    match = re.fullmatch(r'run-([1-9][0-9]{0,18})', data['id'])
    action = data['action']
    note = data.get('note', '').strip()
    if not match or int(match[1]) >= 2**63 or '\0' in note or action not in ('ack', 'resolve', 'notify') or len(note) > 500:
        raise ValueError('无效的处置请求')
    if action == 'ack':
        note = ''
    pk = int(match[1])
    image_url = None
    jpeg = None
    with connection(service.db, require_postgres=service.postgres) as db:
        if not re.fullmatch('[a-f0-9]{32}', data['run']):
            raise ValueError('无效的运行编号')
        db.lock_write('result:' + data['run'])
        row = db.execute(f'''{visible_runs(db)}
            SELECT a.run,a.payload,r.route,r.task,v.config,j.processed_at FROM results a
            {alarm_run_join(db)} JOIN routes v ON v.id=r.route AND v.version=r.version
            LEFT JOIN managed_alarm_jobs j ON j.alarm_id=a.id AND j.run=a.run
            WHERE a.id=? AND a.kind='alarm' AND a.run=?''', (pk, data['run'])).fetchone()
        if not row:
            raise ValueError('未找到对应告警')
        actions = dict(db.execute('SELECT action,note FROM alarm_actions WHERE alarm_id=?', (pk,)).fetchall())
        if action in actions:
            if action == 'resolve' and note != actions[action]:
                raise ValueError('该告警已处置，请刷新记录')
            return {'status': actions[action] if action == 'notify' else action}
        if action == 'resolve' and ('ack' not in actions or not note):
            raise ValueError('请先确认告警并填写处置说明')
        if action == 'notify':
            target_id = data.get('notify_target')
            if 'notify_target' in data and (not isinstance(target_id, str) or not re.fullmatch(r'[a-f0-9]{32}|legacy', target_id)):
                raise ValueError('请选择有效的接收对象')
            config = dingtalk_notify.current(service.home, robot_id=target_id, include_targets=target_id is None)
            group = config['group'] if config else None
            if data.get('revision') != (config['revision'] if config else None):
                raise ValueError('通知渠道已变更，请刷新后重新确认')
            if target_id is None and config and len(config.get('targets', [])) > 1:
                raise ValueError('请选择本条告警的接收对象')
            if ('ack' not in actions or 'resolve' in actions or not group
                    or data.get('group') != group or data.get('confirmed') is not True):
                raise ValueError('仅可人工确认发送已配置渠道的未处置告警')
            if data.get('confirmed_details') is not True:
                raise ValueError('通知将包含相机或视频名称、测点和实测数据，请刷新页面并确认发送内容')
            info = json.loads(row['payload'])
            if not info.get('image') or info['image'] == 'init_frame.jpg':
                raise ValueError('缺少告警证据图')
            import cv2
            import numpy as np
            raw = service.image(row['run'], info['image'])
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
            if frame is None:
                raise ValueError('告警证据图不可读')
            notice = notice_for(row, info)
            if dingtalk_notify.with_image(config):
                if data.get('confirmed_image') is not True:
                    raise ValueError('请明确确认向所选钉钉接收对象分享该现场证据图')
                jpeg = dingtalk_images.encode(frame)
                if not dingtalk_notify.app_mode(config):
                    image_url = dingtalk_images.publish(service.home, config, jpeg)
            channel = ('钉钉应用机器人单聊（文字＋图片）' if config.get('recipient_type') == 'person' else '钉钉应用机器人（文字＋图片）') if dingtalk_notify.app_mode(config) else ('钉钉群（附图）' if image_url else '钉钉群')
            db.execute('INSERT INTO alarm_actions VALUES(?,?,?,?,?)', (pk, 'channel', 'admin', time.time(), channel))
            recipient = ' / '.join(filter(None, (config.get('organization'), group, config.get('name'))))
            db.execute('INSERT INTO alarm_actions VALUES(?,?,?,?,?)', (pk, 'recipient', 'admin', time.time(), recipient))
            note = 'sending'
        db.execute('INSERT INTO alarm_actions VALUES(?,?,?,?,?)', (pk, action, 'admin', time.time(), note))
    if action != 'notify':
        return {'status': action}
    # Reserve before sending. A timeout is not proof of non-delivery; do not auto-retry.
    try:
        if dingtalk_notify.app_mode(config):
            status, _ = dingtalk_notify.send_app(config, jpeg, notice)
        else:
            status = dingtalk_notify.send(config, notice, image_url=image_url)
    except Exception:
        status = 'unknown'
    if image_url and status == 'rejected':
        dingtalk_images.revoke(service.home, image_url)
    with connection(service.db, require_postgres=service.postgres) as db:
        db.execute("UPDATE alarm_actions SET note=? WHERE alarm_id=? AND action='notify'", (status, pk))
    return {'status': status}

