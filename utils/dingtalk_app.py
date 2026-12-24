"""DingTalk application robot: upload local evidence, then send one Markdown message."""
import http.client
import json
import re
import secrets
from urllib.parse import urlencode

from .dingtalk_images import MAX_BYTES

API = 'api.dingtalk.com'
OAPI = 'oapi.dingtalk.com'


class _Rejected(Exception):
    def __init__(self, http_status=None, code=None):
        super().__init__()
        self.http_status = http_status
        self.code = code if isinstance(code, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', code) else None


def _request(host, method, path, body=None, headers=None):
    client = http.client.HTTPSConnection(host, timeout=5)
    try:
        client.request(method, path, body, headers or {})
        reply = client.getresponse()
        if 400 <= reply.status < 500:
            code = None
            try:
                data = json.loads(reply.read(32769))
                if isinstance(data, dict):
                    code = data.get('code')
            except (ValueError, OSError, http.client.HTTPException):
                pass
            raise _Rejected(reply.status, code)
        if not 200 <= reply.status < 300:
            raise ValueError('Unexpected HTTP response')
        data = json.loads(reply.read(32769))
        if not isinstance(data, dict):
            raise ValueError('Unexpected response')
        return data
    finally:
        client.close()


def _json_post(path, data, token=None):
    headers = {'Content-Type': 'application/json; charset=utf-8'}
    if token is not None:
        headers['x-acs-dingtalk-access-token'] = token
    return _request(API, 'POST', path, json.dumps(data, ensure_ascii=False).encode(), headers)


def _field(data, key, pattern):
    value = data.get(key)
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError('Invalid response field')
    return value


def _legacy_ok(data):
    if type(data.get('errcode')) is not int:
        raise ValueError('Missing error code')
    if data['errcode'] != 0:
        raise _Rejected


def _upload(config, jpeg):
    if not isinstance(jpeg, bytes) or not 0 < len(jpeg) <= MAX_BYTES or not jpeg.startswith(b'\xff\xd8'):
        raise ValueError('Invalid evidence JPEG')
    token = _request(OAPI, 'GET', '/gettoken?' + urlencode({
        'appkey': config['client_id'], 'appsecret': config['client_secret']}))
    _legacy_ok(token)
    token = _field(token, 'access_token', r'[!-~]{1,2048}')
    boundary = 'pv-' + secrets.token_hex(16)
    part = (f'--{boundary}\r\nContent-Disposition: form-data; name="media"; filename="evidence.jpg"\r\n'
            f'Content-Type: image/jpeg\r\n\r\n').encode() + jpeg + f'\r\n--{boundary}--\r\n'.encode()
    data = _request(OAPI, 'POST', '/media/upload?' + urlencode({'access_token': token, 'type': 'image'}),
                    part, {'Content-Type': f'multipart/form-data; boundary={boundary}'})
    _legacy_ok(data)
    return _field(data, 'media_id', r'@?[A-Za-z0-9_./+=-]{1,512}')


def _send(config, token, key, params):
    message = dict(robotCode=config['robot_code'], msgKey=key,
                   msgParam=json.dumps(params, ensure_ascii=False))
    if config.get('recipient_type', 'group') == 'person':
        path = '/v1.0/robot/oToMessages/batchSend'
        message['userIds'] = [config['user_id']]
    else:
        path = '/v1.0/robot/groupMessages/send'
        message['openConversationId'] = config['conversation_id']
    result = _json_post(path, message, token)
    _field(result, 'processQueryKey', r'[^\s\x00-\x1f]{1,2048}')


def deliver(config, text, jpeg, *, title, image_label, diagnostics=None):
    """Return (status, stage). Never retry an ambiguous message request."""
    stage = 'authorization'
    try:
        data = _json_post('/v1.0/oauth2/accessToken', dict(
            appKey=config['client_id'], appSecret=config['client_secret']))
        token = _field(data, 'accessToken', r'[!-~]{1,2048}')
        stage = 'upload'
        media_id = _upload(config, jpeg)
        stage = 'message'
        _send(config, token, 'sampleMarkdown', {
            'title': title, 'text': f'{text}\n\n![{image_label}]({media_id})'})
        return 'accepted', stage
    except _Rejected as exc:
        if diagnostics is not None and exc.http_status is not None:
            diagnostics['http_status'] = exc.http_status
            if exc.code:
                diagnostics['error_code'] = exc.code
        return 'rejected', stage
    except Exception:
        return 'unknown', stage
