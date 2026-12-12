import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
import time
from topic_generation_coverage import plan_topic_slots, missing_topic_groups

class HTTPError(Exception):
    def __init__(self, status_code, detail):
        self.status_code = status_code
        super().__init__(detail)

class DistributionTests(TestCase):
    def test_balanced_retrieval_keeps_topics_sharing_a_chunk_beyond_old_limit(self):
        import random
        from sqlalchemy import text, bindparam
        tree = ast.parse(Path('main.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'resolve_learning_scope')
        db = Mock()
        db.execute.return_value.fetchall.return_value = [
            ('shared', 'Source content ' * 20, 'doc', 1, f'Topic {i}', str(i), 'teaching', '', '', 1)
            for i in range(50)]
        ns = dict(SessionLocal=lambda: db, text=text, bindparam=bindparam, random=random,
                  print=lambda *a: None, normalize_chunk_role=lambda role, *a, **kw: role,
                  is_assignment_eligible_chunk_role=lambda role: role == 'teaching',
                  calculate_topic_chunk_score=lambda *a: 1)
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<scope>', 'exec'), ns)
        old = ns['resolve_learning_scope']('p', limit=30)
        balanced = ns['resolve_learning_scope']('p', limit=30, balance_topics=True)
        self.assertEqual(len(old['topics']), 1)
        self.assertEqual(len(balanced['topics']), 50)

    def test_quiz_dispatch_limits_sources_and_preserves_slots_on_refill(self):
        tree = ast.parse(Path('main.py').read_text())
        quiz = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == 'generate_quiz')
        node = next(n for n in quiz.body if isinstance(n, ast.AsyncFunctionDef) and n.name == 'generate_topic_group')
        calls = []
        async def batch(n, style, **kwargs):
            calls.append((n, style, kwargs))
            return [{'question': str(i), 'topic_id': 'model-forged'} for i in range(n)]
        async def run():
            ns = {'generate_batch': batch, 'coverage_gate': asyncio.Semaphore(3),
                  'retrieved_chunks': [dict(chunk_id='1', topic_id='a'), dict(chunk_id='2', topic_id='b')], 'refill_rejections': []}
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<dispatch>', 'exec'), ns)
            plan = plan_topic_slots([dict(id='a', topic='A'), dict(id='b', topic='B')], 5, {}, 'balanced')
            accepted = []
            for group in missing_topic_groups(plan, []):
                accepted.extend(await ns['generate_topic_group'](group))
            missing = accepted.pop(2)
            group = missing_topic_groups(plan, accepted)[0]
            restored = await ns['generate_topic_group'](group, 'refill', tuple(accepted))
            self.assertEqual(restored[0]['_coverage_slot'], missing['_coverage_slot'])
            self.assertEqual(restored[0]['topic_id'], missing['topic_id'])
            self.assertEqual(calls[-1][2]['phase'], 'refill')
            for _, _, kwargs in calls:
                self.assertEqual(len({c['topic_id'] for c in kwargs['source_chunks']}), 1)
        asyncio.run(run())

    def run_flashcards(self, fail=False):
        tree = ast.parse(Path('main.py').read_text())
        node = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == 'generate_flashcards')
        node.decorator_list = []
        node.args.defaults = [ast.Constant(None)] * len(node.args.defaults)
        for arg in node.args.args:
            arg.annotation = None
        ast.fix_missing_locations(node)
        topics = [dict(id=str(i), topic=f'T{i}') for i in range(3)]
        scope = {'topics': topics, 'scope_type': 'global', 'chunks': [dict(chunk_id=str(i), topic_id=str(i), topic=f'T{i}', chunk_text=f'Evidence {i}') for i in range(3)]}
        requests = []
        def create(**kwargs):
            prompt = kwargs['messages'][1]['content']
            material = json.loads(prompt.split('\nMATERIAL: ')[1])
            quotas = json.loads(prompt.split('\nTOPIC QUOTAS: ')[1].split('\nALREADY')[0])
            requests.append(quotas)
            cards = []
            for quota in quotas[:1] if len(requests) == 1 else quotas:
                source = next(c for c in material if c['topic_id'] == quota['topic_id'])
                cards.append(dict(question='Q' + quota['topic_id'], answer='Supported answer', chunk_id='unknown' if fail else source['chunk_id']))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({'flashcards': cards})))])
        db = Mock()
        db.execute.return_value.fetchone.return_value = ['card-id']
        ns = dict(asyncio=asyncio, json=json, time=time, print=lambda *a: None,
                  SessionLocal=lambda: db, resolve_learning_scope=lambda **kw: scope,
                  load_generation_coverage=lambda *a: {}, plan_topic_slots=plan_topic_slots,
                  missing_topic_groups=missing_topic_groups, text=lambda sql: sql, HTTPException=HTTPError,
                  client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
                  cost=SimpleNamespace(bind_call=lambda fn, **kw: fn, enabled=lambda: False, outcome=lambda *a: None))
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<flashcards>', 'exec'), ns)
        if fail:
            with self.assertRaises(HTTPError) as error:
                asyncio.run(ns['generate_flashcards']('p', {'num_cards': 3}, {'id': 'u'}))
            self.assertEqual(error.exception.status_code, 503)
            db.commit.assert_not_called()
            db.execute.assert_not_called()
            self.assertEqual(len(requests), 3)
        else:
            result = asyncio.run(ns['generate_flashcards']('p', {'num_cards': 3}, {'id': 'u'}))
            self.assertEqual({c['topic_id'] for c in result['flashcards']}, {'0', '1', '2'})
            self.assertEqual(len(requests), 2)
            self.assertEqual(len(requests[1]), 2)
            db.commit.assert_called_once()
            self.assertEqual(db.execute.call_count, 3)
        db.close.assert_called_once()

    def test_flashcard_refill_targets_only_uncovered_topics(self):
        self.run_flashcards()

    def test_invalid_flashcard_sources_cannot_save_partial_deck(self):
        self.run_flashcards(fail=True)
