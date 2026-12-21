"""DingTalk group webhook settings; no legacy credential migration or fallback."""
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
from . import dingtalk_images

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
    return config


def current(home):
    try:
        config = load(home)
        return config if config and config['mode'] == 'ding' else None
    except Exception:
        return None


def _save(home, config):
    tmp = home / (FILE + '.' + secrets.token_hex(8))
    try:
        tmp.write_bytes(protect(json.dumps(config).encode()))
        tmp.replace(home / FILE)
    finally:
        tmp.unlink(missing_ok=True)


def send(config, alarm_id=None, *, image_url=None):
    stamp = str(int(time.time() * 1000))
    secret = config['secret']
    digest = hmac.digest(secret.encode(), (stamp + '\n' + secret).encode(), 'sha256')
    query = urlencode(dict(access_token=config['token'], timestamp=stamp, sign=base64.b64encode(digest)))
    text = '【监测告警】' + ('测试通知，无需处置。' if alarm_id is None else
                         f'编号 run-{alarm_id}，请在本机监测看板核对证据并处置。')
    if image_url:
        title = '【监测告警】' + ('附图测试' if alarm_id is None else '柔性光伏支架')
        detail = ('**测试通知 · 无需处置**\n\n下图为合成示意图，不含现场数据。' if alarm_id is None else
                  f'**告警编号：** run-{alarm_id}\n\n请在本机监测看板核对证据并处置。')
        label = '测试示意图' if alarm_id is None else '现场证据图'
        markdown = (f'### {title}\n\n{detail}\n\n![{label}]({image_url})\n\n'
                    '> 图片链接约 30 分钟有效，请勿转发。')
        message = dict(msgtype='markdown', markdown=dict(title=title, text=markdown))
    else:
        message = dict(msgtype='text', text=dict(content=text))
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


def _settings(config, routes):
    cfg = config or {}
    return dict(mode=cfg.get('mode', 'off'), revision=cfg.get('revision', ''),
                group=cfg.get('group', ''), image_origin=cfg.get('image_origin', ''), routes=[dict(id=rid, version=version,
                        bound=cfg.get('bindings', {}).get(rid, {}).get('version') == version)
                        for rid, version in routes.items()])


def dispatch(service, action, data):
    from .alarm_actions import live
    from .managed_db import connection
    with _lock:
        try:
            old = load(service.home)
        except Exception:
            raise ValueError('无法读取钉钉设置，请检查看板运行账户和本地加密文件') from None
        if action == 'notification-test':
            if (not old or old['mode'] != 'ding' or data.get('confirmed') is not True
                    or data.get('revision') != old['revision']):
                raise ValueError('请刷新设置并确认向已保存的目标群发送测试消息')
        else:
            with connection(service.db, require_postgres=service.postgres) as db:
                rows = db.execute('''SELECT id,version,config FROM routes r WHERE
                    version=(SELECT MAX(version) FROM routes WHERE id=r.id) ORDER BY id''').fetchall()
            routes = {row['id']: row['version'] for row in rows if live(row['config'])}
            state = _settings(old, routes)
            if action == 'notification-settings':
                return state
            if data.get('revision') != state['revision']:
                raise ValueError('设置已更新，请刷新后再保存')
            mode = data.get('mode')
            config = dict(mode=mode, revision=secrets.token_hex(16), bindings={})
            if mode == 'ding':
                group = data.get('group', '').strip()
                if not re.fullmatch(r'[\w .（）()\-]{1,36}', group):
                    raise ValueError('请填写 1–36 字符的钉钉群别名')
                url, secret = data.get('webhook', '').strip(), data.get('secret', '').strip()
                if not url and not secret and old and old['mode'] == 'ding' and group == old['group']:
                    token, secret = old['token'], old['secret']
                else:
                    token = ding_token(url)
                    if not re.fullmatch(r'SEC[A-Za-z0-9_-]{16,160}', secret):
                        raise ValueError('请填写有效的 SEC 开头的加签密钥')
                picks = data.get('routes')
                if not isinstance(picks, dict) or any(type(v) is not int or routes.get(k) != v for k, v in picks.items()):
                    raise ValueError('路线已变更，请刷新后重新选择实时路线')
                base = data.get('image_origin', (old or {}).get('image_origin', ''))
                config.update(group=group, token=token, secret=secret,
                              image_origin=dingtalk_images.origin(base) if base != '' else '',
                              bindings={k: dict(name=group, version=v, revision=config['revision']) for k,v in picks.items()})
            elif mode != 'off':
                raise ValueError('仅可选择关闭或钉钉群机器人')
            _save(service.home, config)
            return _settings(config, routes)
    if not old.get('image_origin'):
        return {'status': send(old)}
    image_url = dingtalk_images.publish(service.home, old, dingtalk_images.encode(dingtalk_images.sample()))
    status = send(old, image_url=image_url)
    if status == 'rejected':
        dingtalk_images.revoke(service.home, image_url)
    return {'status': status}
