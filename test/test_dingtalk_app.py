import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from utils import dingtalk_app as app, dingtalk_notify as notify


class AppRobotTests(unittest.TestCase):
    config = dict(client_id='dingexample', client_secret='dummysecret',
                  robot_code='dingexample', conversation_id='cidexample')
    jpeg = b'\xff\xd8demo\xff\xd9'
    responses = [dict(accessToken='modern'), dict(errcode=0, access_token='legacy'),
                 dict(errcode=0, media_id='@uploaded'), dict(processQueryKey='queued')]

    def test_transport_sends_one_markdown_message_per_target(self):
        for routing, endpoint, receiver in [
            ({}, 'groupMessages/send', {'openConversationId': 'cidexample'}),
            ({'recipient_type': 'person', 'user_id': 'manager001'},
             'oToMessages/batchSend', {'userIds': ['manager001']}),
        ]:
            with self.subTest(endpoint=endpoint), patch.object(app, '_request', side_effect=self.responses) as http:
                self.assertEqual(app.deliver({**self.config, **routing}, '告警详情', self.jpeg,
                                             title='支架告警', image_label='现场证据图'), ('accepted', 'message'))
            calls = [c.args for c in http.call_args_list]
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[0][:3], (app.API, 'POST', '/v1.0/oauth2/accessToken'))
            self.assertEqual(json.loads(calls[0][3]), dict(appKey='dingexample', appSecret='dummysecret'))
            self.assertEqual(calls[1][:2], (app.OAPI, 'GET'))
            self.assertEqual(calls[2][:2], (app.OAPI, 'POST'))
            upload = urlsplit(calls[2][2])
            self.assertEqual(upload.path, '/media/upload')
            self.assertEqual(parse_qs(upload.query), dict(access_token=['legacy'], type=['image']))
            self.assertIn(b'name="media"; filename="evidence.jpg"', calls[2][3])
            self.assertIn(self.jpeg, calls[2][3])
            send = calls[3]
            self.assertEqual(send[:3], (app.API, 'POST', '/v1.0/robot/' + endpoint))
            self.assertEqual(send[4]['x-acs-dingtalk-access-token'], 'modern')
            message = json.loads(send[3])
            params = json.loads(message.pop('msgParam'))
            self.assertEqual(message, dict(robotCode='dingexample', msgKey='sampleMarkdown', **receiver))
            self.assertEqual(params, dict(title='支架告警', text='告警详情\n\n![现场证据图](@uploaded)'))

    def test_failures_stop_at_current_stage_without_retry(self):
        for responses, expected in [
            ([app._Rejected()], ('rejected', 'authorization')),
            ([*self.responses[:2], {'errcode': 7}], ('rejected', 'upload')),
            ([*self.responses[:2], {'errcode': 0, 'media_id': 'https://bad'}], ('unknown', 'upload')),
            ([*self.responses[:3], TimeoutError()], ('unknown', 'message')),
            ([*self.responses[:3], app._Rejected()], ('rejected', 'message')),
        ]:
            with self.subTest(expected=expected), patch.object(app, '_request', side_effect=responses) as http:
                self.assertEqual(app.deliver(self.config, 'test', self.jpeg, title='test', image_label='demo'), expected)
                self.assertEqual(http.call_count, len(responses))

    def test_rejection_exposes_only_http_status_and_error_code(self):
        from unittest.mock import Mock

        for body, expected in [
            (b'{"code":"Forbidden.Test","message":"sensitive"}', dict(http_status=403, error_code='Forbidden.Test')),
            (b'{"code":"invalid value","message":"sensitive"}', dict(http_status=403)),
            (b'not json', dict(http_status=403)),
        ]:
            with self.subTest(body=body), patch.object(app.http.client, 'HTTPSConnection') as connection:
                connection.return_value.getresponse.return_value = Mock(status=403, read=Mock(return_value=body))
                with self.assertRaises(app._Rejected) as caught:
                    app._request(app.API, 'POST', '/test')
                diagnostics = {}
                with patch.object(app, '_request', side_effect=[*self.responses[:3], caught.exception]):
                    self.assertEqual(app.deliver(self.config, 'test', self.jpeg, title='test', image_label='demo',
                                                 diagnostics=diagnostics), ('rejected', 'message'))
                self.assertEqual(diagnostics, expected)

    def test_config_selection_does_not_expose_credentials_or_use_webhook(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(notify, 'protect', side_effect=lambda raw, **_: raw):
            svc = SimpleNamespace(home=Path(folder))
            save = lambda **data: notify.dispatch(svc, 'notification-save', data)
            webhook = save(mode='ding', revision='', image_origin='https://images.example.com', new_robot=dict(
                group='test', name='webhook', webhook='https://oapi.dingtalk.com/robot/send?access_token='+'x'*32,
                secret='SEC'+'x'*32))
            view = save(mode='ding_app', revision=webhook['revision'], new_robot=dict(
                group='test', name='app', **self.config))
            self.assertEqual(notify.current(svc.home)['client_secret'], self.config['client_secret'])
            for value in self.config.values():
                self.assertNotIn(value, json.dumps(view))
            self.assertEqual(view['image_origin'], 'https://images.example.com')
            with self.assertRaises(ValueError):
                save(mode='ding', revision=view['revision'], robot_id=view['robot_id'])
            with patch.object(app, 'deliver', return_value=('accepted', 'message')) as deliver, \
                    patch.object(notify, 'send') as legacy, patch.object(notify.dingtalk_images, 'publish') as publish:
                data = dict(revision=view['revision'], robot_id=view['robot_id'], confirmed=True)
                self.assertEqual(notify.dispatch(svc, 'notification-test', data)['status'], 'accepted')
                self.assertTrue(deliver.call_args.args[2].startswith(b'\xff\xd8'))
                legacy.assert_not_called()
                publish.assert_not_called()


    def test_edit_targets_in_place_without_enabling_or_sending(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(notify, 'protect', side_effect=lambda raw, **_: raw), \
                patch.object(notify, 'send') as send, patch.object(notify, 'send_app') as send_app:
            svc = SimpleNamespace(home=Path(folder))
            save = lambda **data: notify.dispatch(svc, 'notification-save', data)
            edit = lambda view, rid, **robot: notify.dispatch(svc, 'notification-edit', dict(
                revision=view['revision'], robot_id=rid, robot=robot))
            hook = save(mode='ding', revision='', image_origin='https://images.example.com', new_robot=dict(
                group='group', name='hook', webhook='https://oapi.dingtalk.com/robot/send?access_token='+'x'*32,
                secret='SEC'+'x'*32))
            hook_id = hook['robot_id']
            view = save(mode='ding_app', revision=hook['revision'], new_robot=dict(group='group', name='app', **self.config))
            app_id = view['robot_id']
            other = save(mode='ding_app', revision=view['revision'], new_robot=dict(
                group='other', name='app', **self.config))
            other_id = other['robot_id']
            with self.assertRaisesRegex(ValueError, '已登记'):
                edit(other, app_id, group='other')
            with self.assertRaisesRegex(ValueError, '群会话 ID'):
                edit(other, app_id, conversation_id='wrong')
            updated = edit(other, app_id, organization='恢弘集团', conversation_id='cidnew=')
            self.assertEqual((updated['mode'], updated['robot_id']), ('ding_app', other_id))
            self.assertNotEqual(updated['revision'], other['revision'])
            self.assertEqual(notify.current(svc.home, robot_id=app_id)['conversation_id'], 'cidnew=')
            self.assertEqual(notify.current(svc.home, robot_id=app_id)['client_secret'], self.config['client_secret'])
            self.assertEqual(notify.current(svc.home)['conversation_id'], self.config['conversation_id'])
            self.assertNotIn('cidnew=', json.dumps(updated))
            with self.assertRaisesRegex(ValueError, '刷新'):
                edit(other, app_id, conversation_id='cidstale')
            with self.assertRaisesRegex(ValueError, 'userId'):
                edit(updated, app_id, recipient_type='person')
            person = edit(updated, app_id, recipient_type='person', user_id='test-user')
            target = notify.current(svc.home, robot_id=app_id)
            self.assertEqual(target['user_id'], 'test-user')
            self.assertNotIn('conversation_id', target)
            edited_hook = edit(person, hook_id, group='renamed',
                               webhook='https://oapi.dingtalk.com/robot/send?access_token='+'y'*32)
            self.assertEqual((edited_hook['mode'], edited_hook['robot_id']), ('ding_app', other_id))
            self.assertEqual(edited_hook['image_origin'], 'https://images.example.com')
            stored_hook = notify.load(svc.home)['robots'][hook_id]
            self.assertEqual((stored_hook['group'], stored_hook['token'], stored_hook['secret']),
                             ('renamed', 'y'*32, 'SEC'+'x'*32))
            send.assert_not_called()
            send_app.assert_not_called()
