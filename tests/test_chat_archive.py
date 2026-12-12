import json
import unittest
from unittest.mock import MagicMock
from uuid import uuid4
from fastapi import FastAPI
from fastapi.testclient import TestClient
from chat_archive import archive_router

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        factory = MagicMock()
        factory.return_value.__enter__.return_value = self.db
        app = FastAPI()
        app.include_router(archive_router(factory, lambda: {'id': 'student'}))
        self.client = TestClient(app)
        self.path = f'/projects/{uuid4()}/chat-archive'
        self.id = str(uuid4())
        self.payload = {'activity': 'ask', 'title': 'Ripasso', 'subject': 'Biologia',
                        'messages': [{'role': 'user', 'content': 'Perché?'},
                                     {'role': 'assistant', 'content': 'Risposta',
                                      'sources': [{'document': 'appunti.pdf', 'page': 3}]}]}

    def test_every_operation_requires_owned_project(self):
        self.db.execute.return_value.first.return_value = None
        for method, suffix in [('get', ''), ('get', '/'+self.id), ('put', '/'+self.id), ('delete', '/'+self.id)]:
            with self.subTest(method=method, suffix=suffix):
                self.db.reset_mock()
                response = getattr(self.client, method)(self.path+suffix, **({'json': self.payload} if method == 'put' else {}))
                self.assertEqual(response.status_code, 404)
                self.assertEqual(self.db.execute.call_count, 1)
                self.assertEqual(self.db.execute.call_args.args[1]['user_id'], 'student')
                self.db.commit.assert_not_called()

    def test_save_is_same_identity_upsert_preserving_sources(self):
        self.db.execute.return_value.mappings.return_value.first.return_value = {'id': self.id}
        for content in ['Risposta', 'Risposta aggiornata']:
            self.payload['messages'][1]['content'] = content
            response = self.client.put(self.path+'/'+self.id, json=self.payload)
            self.assertEqual(response.status_code, 200)
            sql, params = self.db.execute.call_args.args
            self.assertIn('on conflict (id) do update', str(sql))
            self.assertIn('chat_archives.project_id=excluded.project_id', str(sql))
            self.assertEqual(params['id'], self.id)
            self.assertEqual(json.loads(params['messages'])[1]['sources'], [{'document': 'appunti.pdf', 'page': 3}])

    def test_conflicting_identity_cannot_overwrite_other_project(self):
        self.db.execute.return_value.mappings.return_value.first.return_value = None
        self.assertEqual(self.client.put(self.path+'/'+self.id, json=self.payload).status_code, 409)
        self.db.commit.assert_not_called()

    def test_only_supported_bounded_nonempty_snapshots(self):
        for changes in [{'activity': 'quiz'}, {'activity': 'flashcard'}, {'messages': []}, {'title': ' '},
                        {'messages': [{'role': 'assistant', 'content': 'x'*100001}]}]:
            with self.subTest(changes=list(changes)):
                self.assertEqual(self.client.put(self.path+'/'+self.id, json={**self.payload, **changes}).status_code, 422)
        self.db.execute.assert_not_called()

    def test_list_does_not_return_message_bodies_and_paginates(self):
        self.db.execute.return_value.mappings.return_value.all.return_value = [{'id': str(uuid4())} for _ in range(51)]
        data = self.client.get(self.path+'?offset=50').json()
        self.assertEqual(len(data['items']), 50)
        self.assertTrue(data['has_more'])
        self.assertEqual(self.db.execute.call_args.args[1]['offset'], 50)

    def test_delete_is_scoped_and_idempotent(self):
        for _ in range(2):
            self.assertEqual(self.client.delete(self.path+'/'+self.id).status_code, 200)
        sql, params = self.db.execute.call_args.args
        self.assertIn('id=:id and project_id=:project_id', str(sql))
        self.assertEqual(params['id'], self.id)

if __name__ == '__main__':
    unittest.main()
