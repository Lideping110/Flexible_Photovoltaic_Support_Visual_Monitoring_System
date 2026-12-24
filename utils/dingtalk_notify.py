"""DingTalk webhook and application robot settings for manual group alerts."""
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
from . import alarm_message, dingtalk_app, dingtalk_images

FILE = 'dingtalk.dpapi'
HOST = 'oapi.dingtalk.com'
MODES = ('ding', 'ding_app')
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
    if config['mode'] not in ('off', *MODES):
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


def _targets(config):
    return sorted((_public_robot(rid, robot) for rid, robot in config['robots'].items()
                   if robot.get('mode', 'ding') == config['mode']),
                  key=lambda r: (r.get('organization', ''), r['group'], r.get('recipient_type', ''), r['name'], r['id']))


def _active(config, robot_id=None):
    if config and config['mode'] in MODES:
        rid = config['robot_id'] if robot_id is None else robot_id
        if not isinstance(rid, str):
            return None
        robot = config['robots'].get(rid)
        if robot and robot.get('mode', 'ding') == config['mode']:
            return {**{k: v for k, v in config.items() if k != 'robots'}, **robot, 'robot_id': rid}
    return None


def current(home, *, robot_id=None, include_targets=False):
    try:
        config = load(home)
        active = _active(config, robot_id)
        if include_targets and active:
            active['targets'] = _targets(config)
        return active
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


def app_mode(config):
    return config.get('mode') == 'ding_app'


def with_image(config):
    return app_mode(config) or bool(config.get('image_origin'))


def send_app(config, jpeg, notice=None, *, diagnostics=None):
    if notice:
        title = f'{notice.headline}｜{notice.name}'
        text = notice.markdown_details() + '\n\n**报警证据**'
        label = notice.image_label
    else:
        title = '【监测告警】附图测试'
        text = f'### {title}\n\n**测试通知 · 无需处置**\n\n下图为合成示意图，不含现场数据。'
        label = '合成示意图'
    return dingtalk_app.deliver(config, text, jpeg, title=title, image_label=label, diagnostics=diagnostics)


def _public_robot(rid, robot):
    view = dict(id=rid, group=robot['group'], name=robot['name'], mode=robot.get('mode', 'ding'))
    if app_mode(view):
        view.update(organization=robot.get('organization', ''),
                    recipient_type=robot.get('recipient_type', 'group'))
    return view


def _settings(config):
    robots = [_public_robot(rid, robot) for rid, robot in config['robots'].items()]
    return dict(mode=config['mode'], revision=config['revision'], robot_id=config['robot_id'],
                examples=alarm_message.examples(), severity_rule=alarm_message.RULE,
                robots=sorted(robots, key=lambda r: (r['group'], r['name'])), image_origin=config['image_origin'])


def _label(value, field):
    if not isinstance(value, str) or not re.fullmatch(r'[\w .（）()\-]{1,36}', value.strip()):
        raise ValueError(f'请填写 1–36 字符的{field}')
    return value.strip()


def _credential(data, key, label, pattern=r'[A-Za-z0-9_+/=.~-]{1,256}'):
    value = data.get(key)
    if not isinstance(value, str) or not re.fullmatch(pattern, value.strip()):
        raise ValueError(f'请填写有效的{label}')
    return value.strip()


def _robot_config(mode, new, robots, rid=None):
    old = robots[rid] if rid is not None else {}
    group = _label(new.get('group', old.get('group')), '接收对象别名' if mode == 'ding_app' else '钉钉群别名')
    name = _label(new.get('name', old.get('name')), '机器人名称')
    others = (r for key, r in robots.items() if key != rid and r.get('mode', 'ding') == mode)

    def field(key, label, pattern=r'[A-Za-z0-9_+/=.~-]{1,256}'):
        if key not in new and key in old:
            return old[key]
        return _credential(new, key, label, pattern)

    if mode == 'ding_app':
        organization = _label(new['organization'], '组织别名') if 'organization' in new else old.get('organization', '')
        recipient_type = new.get('recipient_type', old.get('recipient_type', 'group'))
        if recipient_type not in ('person', 'group'):
            raise ValueError('请选择群聊或指定人员')
        if any((r.get('organization', ''), r.get('recipient_type', 'group'), r['group'], r['name'])
               == (organization, recipient_type, group, name) for r in others):
            raise ValueError('同一组织下，此类型的同名接收对象和机器人已登记')
        credentials = dict(client_id=field('client_id', 'Client ID（AppKey）'),
                           client_secret=field('client_secret', 'Client Secret（AppSecret）'),
                           robot_code=field('robot_code', '机器人编码'),
                           organization=organization, recipient_type=recipient_type)
        # A change between personal and group delivery must supply the new destination.
        key, label, pattern = ('user_id', '接收人 userId', r'[A-Za-z0-9_+/=.~-]{1,256}') if recipient_type == 'person' else (
            'conversation_id', '群会话 ID', r'cid[A-Za-z0-9_+/=-]{1,253}')
        credentials[key] = (field(key, label, pattern) if recipient_type == old.get('recipient_type', 'group')
                            else _credential(new, key, label, pattern))
    else:
        if any((r['group'], r['name']) == (group, name) for r in others):
            raise ValueError('同一群不能重复注册同名机器人')
        url = new.get('webhook')
        if 'webhook' in new or 'token' not in old:
            token = ding_token(url.strip() if isinstance(url, str) else '')
        else:
            token = old['token']
        credentials = dict(token=token, secret=field('secret', 'SEC 开头的加签密钥', r'SEC[A-Za-z0-9_-]{16,160}'))
    return dict(group=group, name=name, mode=mode, **credentials)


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
            rid = data.get('robot_id')
            active = _active(config, rid) if isinstance(rid, str) else None
            if not active or data.get('confirmed') is not True:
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
                    remaining = _targets(config)
                    if remaining:
                        config['robot_id'] = remaining[0]['id']
                    else:
                        config.update(mode='off', robot_id='')
            elif action == 'notification-edit':
                rid, edits = data.get('robot_id'), data.get('robot')
                if not isinstance(rid, str) or rid not in robots or not isinstance(edits, dict):
                    raise ValueError('请选择要编辑的机器人并填写配置')
                robots[rid] = _robot_config(robots[rid].get('mode', 'ding'), edits, robots, rid)
            elif data.get('mode') == 'off':
                config.update(mode='off', robot_id='')
            elif data.get('mode') in MODES:
                mode = data['mode']
                rid = data.get('robot_id')
                if 'new_robot' in data:
                    new = data['new_robot']
                    if rid or not isinstance(new, dict):
                        raise ValueError('请选择已有机器人或填写新机器人')
                    rid = secrets.token_hex(16)
                    robots[rid] = _robot_config(mode, new, robots)
                if not isinstance(rid, str) or rid not in robots or robots[rid].get('mode', 'ding') != mode:
                    raise ValueError('请选择与通知方式匹配的钉钉机器人')
                if mode == 'ding':
                    base = data.get('image_origin', config['image_origin'])
                    config['image_origin'] = dingtalk_images.origin(base) if base != '' else ''
                config.update(mode=mode, robot_id=rid)
            else:
                raise ValueError('请选择有效的通知方式')
            _save(service.home, config)
            return _settings(config)
    if app_mode(active):
        diagnostics = {}
        status, stage = send_app(active, dingtalk_images.encode(dingtalk_images.sample()), diagnostics=diagnostics)
        return dict(status=status, stage=stage, **diagnostics)
    if not active.get('image_origin'):
        return {'status': send(active)}
    image_url = dingtalk_images.publish(service.home, active, dingtalk_images.encode(dingtalk_images.sample()))
    status = send(active, image_url=image_url)
    if status == 'rejected':
        dingtalk_images.revoke(service.home, image_url)
    return {'status': status}
