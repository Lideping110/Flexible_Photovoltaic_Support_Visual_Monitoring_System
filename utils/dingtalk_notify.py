"""DingTalk group webhook settings; one selected recipient for manual alerts."""
import base64
import hmac
import http.client
import json
import re
import secrets
import time
from threading import Lock
from urllib.parse import urlencode

from camera_manager import protect
from . import alarm_message, dingtalk_images

FILE = 'dingtalk.dpapi'
HOST = 'oapi.dingtalk.com'
_lock = Lock()


def ding_token(url):
    match = re.fullmatch(r'https://oapi\.dingtalk\.com/robot/send\?access_token=([A-Za-z0-9_-]{16,160})', url)
    if not match:
        raise ValueError('请填写钉钉自定义机器人的完整 HTTPS Webhook')
    return match[1]


def load(home):
    try:
        raw = (home / FILE).read_bytes()
    except FileNotFoundError:
        return None
    config = json.loads(protect(raw, decrypt=True))
    if config['mode'] not in ('off', 'ding'):
        raise ValueError('钉钉设置不可读取')
    if 'robots' not in config:
        # Preserve a deployed single robot and published image revision.
        if config['mode'] == 'ding':
            keys = ('group', 'token', 'secret')
            config['robots'] = {'legacy': {**{k: config.pop(k) for k in keys}, 'name': '原有机器人'}}
            config['robot_id'] = 'legacy'
        else:
            config.update(robots={}, robot_id='')
    config.pop('bindings', None)  # Ignore legacy per-route restrictions.
    return config


def _active(config):
    if config and config['mode'] == 'ding':
        robot = config['robots'].get(config['robot_id'])
        if robot:
            return {**{k: v for k, v in config.items() if k != 'robots'}, **robot}
    return None


def current(home):
    try:
        return _active(load(home))
    except Exception:
        return None


def _save(home, config):
    tmp = home / (FILE + '.' + secrets.token_hex(8))
    try:
        tmp.write_bytes(protect(json.dumps(config).encode()))
        tmp.replace(home / FILE)
    finally:
        tmp.unlink(missing_ok=True)


def send(config, notice: alarm_message.Notice | None = None, *, image_url=None):
    stamp = str(int(time.time() * 1000))
    secret = config['secret']
    digest = hmac.digest(secret.encode(), (stamp + '\n' + secret).encode(), 'sha256')
    query = urlencode(dict(access_token=config['token'], timestamp=stamp, sign=base64.b64encode(digest)))
    if notice is not None:
        message = notice.message(image_url)
    elif image_url:
        title = '【监测告警】附图测试'
        text = (f'### {title}\n\n**测试通知 · 无需处置**\n\n下图为合成示意图，不含现场数据。\n\n'
                f'![测试示意图]({image_url})\n\n> 图片链接约 30 分钟有效，请勿转发。')
        message = dict(msgtype='markdown', markdown=dict(title=title, text=text))
    else:
        message = dict(msgtype='text', text=dict(content='【监测告警】测试通知，无需处置。'))
    body = json.dumps(message, ensure_ascii=False).encode()
    client = http.client.HTTPSConnection(HOST, timeout=8)
    try:
        client.request('POST', '/robot/send?' + query, body, headers={'Content-Type':'application/json; charset=utf-8'})
        reply = client.getresponse()
        if reply.status != 200:
            return 'rejected' if 400 <= reply.status < 500 else 'unknown'
        code = json.loads(reply.read(16384)).get('errcode')
        return ('accepted' if code == 0 else 'rejected') if type(code) is int else 'unknown'
    except Exception:
        return 'unknown'
    finally:
        client.close()


def _settings(config):
    robots = [dict(id=rid, group=r['group'], name=r['name']) for rid, r in config['robots'].items()]
    return dict(mode=config['mode'], revision=config['revision'], robot_id=config['robot_id'],
                examples=alarm_message.examples(), severity_rule=alarm_message.RULE,
                robots=sorted(robots, key=lambda r: (r['group'], r['name'])), image_origin=config['image_origin'])


def _label(value, field):
    if not isinstance(value, str) or not re.fullmatch(r'[\w .（）()\-]{1,36}', value.strip()):
        raise ValueError(f'请填写 1–36 字符的{field}')
    return value.strip()


def dispatch(service, action, data):
    with _lock:
        try:
            config = load(service.home) or dict(mode='off', revision='', robots={}, robot_id='')
        except Exception:
            raise ValueError('无法读取钉钉设置，请检查看板运行账户和本地加密文件') from None
        config.setdefault('image_origin', '')
        if action != 'notification-settings' and data.get('revision') != config['revision']:
            raise ValueError('设置已更新，请刷新后再操作')
        if action == 'notification-test':
            active = _active(config)
            if not active or data.get('confirmed') is not True or data.get('robot_id') != config['robot_id']:
                raise ValueError('请先保存目标机器人，再确认发送测试消息')
        else:
            if action == 'notification-settings':
                return _settings(config)
            config['revision'] = secrets.token_hex(16)
            robots = config['robots']
            if action == 'notification-delete':
                rid = data.get('robot_id')
                if not isinstance(rid, str) or rid not in robots or data.get('confirmed') is not True:
                    raise ValueError('请选择并确认要删除的机器人')
                del robots[rid]
                if rid == config['robot_id']:
                    config.update(mode='off', robot_id='')
            elif data.get('mode') == 'off':
                config.update(mode='off', robot_id='')
            elif data.get('mode') == 'ding':
                rid = data.get('robot_id')
                if 'new_robot' in data:
                    new = data['new_robot']
                    if rid or not isinstance(new, dict):
                        raise ValueError('请选择已有机器人或填写新机器人')
                    group = _label(new.get('group'), '钉钉群别名')
                    name = _label(new.get('name'), '机器人名称')
                    if any((r['group'], r['name']) == (group, name) for r in robots.values()):
                        raise ValueError('同一群不能重复注册同名机器人')
                    token = ding_token(new.get('webhook', '').strip())
                    secret = new.get('secret', '').strip()
                    if not re.fullmatch(r'SEC[A-Za-z0-9_-]{16,160}', secret):
                        raise ValueError('请填写有效的 SEC 开头的加签密钥')
                    rid = secrets.token_hex(16)
                    robots[rid] = dict(group=group, name=name, token=token, secret=secret)
                if not isinstance(rid, str) or rid not in robots:
                    raise ValueError('请选择钉钉机器人')
                base = data.get('image_origin', config['image_origin'])
                config.update(mode='ding', robot_id=rid, image_origin=dingtalk_images.origin(base) if base != '' else '')
            else:
                raise ValueError('仅可选择关闭或钉钉群机器人')
            _save(service.home, config)
            return _settings(config)
    if not active.get('image_origin'):
        return {'status': send(active)}
    image_url = dingtalk_images.publish(service.home, active, dingtalk_images.encode(dingtalk_images.sample()))
    status = send(active, image_url=image_url)
    if status == 'rejected':
        dingtalk_images.revoke(service.home, image_url)
    return {'status': status}
