"""Exercise the endpoint availability gates without network or AI calls."""
import ast
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
from topic_generation_coverage import plan_topic_slots

class HTTPError(Exception):
    def __init__(self, status_code, detail):
        self.status_code = status_code
        super().__init__(detail)

class SourceSelectionTests(TestCase):
    def gate(self, activity, topics):
        tree = ast.parse(Path('main.py').read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
                  and n.name == 'generate_' + activity)
        body = fn.body if activity == 'quiz' else next(n for n in fn.body if isinstance(n, ast.Try)).body
        start = next(i for i,n in enumerate(body) if isinstance(n, ast.Assign)
                     and any(isinstance(t,ast.Name) and t.id=='scope' for t in n.targets)) + 1
        end = next(i for i,n in enumerate(body[start:], start) if isinstance(n,ast.If)
                   and isinstance(n.test,ast.UnaryOp)
                   and ((isinstance(n.test.operand,ast.Subscript)) if activity=='quiz'
                        else isinstance(n.test.operand,ast.Name) and n.test.operand.id=='context_chunks')) + 1
        if activity == 'flashcards':
            end = next(i for i,n in enumerate(body) if isinstance(n,ast.Assign)
                       and any(isinstance(t,ast.Name) and t.id=='coverage' for t in n.targets))
        ns = dict(scope={'topics':topics,'chunks':[{'topic_id':t['id']} for t in topics], 'scope_type':'selected'},
                  topic_ids=['a','b'], project_id='p', db=Mock(), json=json, print=Mock(), HTTPException=HTTPError)
        exec(compile(ast.Module(body=body[start:end],type_ignores=[]),'<availability>','exec'),ns)
        return ns

    def test_partial_selection_continues_and_redistributes_inside_scope(self):
        for activity in ('quiz','flashcards'):
            with self.subTest(activity=activity):
                ns=self.gate(activity,[{'id':'b','topic':'B'}])
                plan=plan_topic_slots(ns['scope']['topics'],5,{})
                self.assertEqual(len(plan),5)
                self.assertEqual({s['topic_id'] for s in plan},{'b'})
                self.assertEqual(ns['unavailable_topics'],{'a'})

    def test_empty_selection_fails_before_generation(self):
        for activity in ('quiz','flashcards'):
            with self.subTest(activity=activity), self.assertRaises(HTTPError) as caught:
                self.gate(activity,[])
            self.assertEqual(caught.exception.status_code,422)
