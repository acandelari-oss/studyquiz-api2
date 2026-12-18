"""Offline service contracts: fake provider and read-only DB, real validation."""
import asyncio
import ast
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch, AsyncMock
from fastapi import HTTPException
import quiz_generation_service as quiz
import flashcard_generation_service as cards
from quiz_preparation import prepare_quiz_questions

class ReadOnlyDB:
    def __init__(self, owned=True): self.owned=owned; self.queries=[]
    def execute(self, query, params):
        q=' '.join(str(query).lower().split());self.queries.append(q)
        if not q.startswith('select '): raise AssertionError('Generation attempted a write: '+q)
        if 'select id, name from projects' in q:
            return NS(fetchone=lambda: ('p','Project') if self.owned else None)
        if 'select topic, category' in q: return NS(fetchall=lambda:[('Topic','Category')])
        return NS(fetchall=lambda:[])

class GenerationServiceTests(unittest.TestCase):
    def setUp(self):
        self.db=ReadOnlyDB()
        self.chunk=dict(chunk_id=1,topic_id='t',topic='Topic',chunk_text='The source defines mechanism Alpha.',doc_title='source.pdf',page=5)
        self.scope=dict(chunks=[self.chunk],topics=[{'id':'t','topic':'Topic'}],scope_type='project',chunk_count=1,topic_map={})
        self.resolve=Mock(return_value=self.scope)
        self.request=NS(num_questions=1,difficulty='medium',language='English',question_style='exam',topic_ids=[],topics=[])
        self.request.dict=lambda: {k:v for k,v in vars(self.request).items() if k!='dict'}
        self.provider=Mock()
        self.client=NS(chat=NS(completions=NS(create=self.provider)),embeddings=NS(create=Mock(return_value=NS(data=[NS(embedding=[0.1])]))))
        self.question=dict(question='Which mechanism is defined in the supplied material?',options=['Alpha','Beta','Gamma','Delta','Epsilon'],correct=0,explanation='The supplied source explicitly defines Alpha.',source_chunk_ids=['1'],topic='Topic')
        # Load the existing pure rules without importing the app or its environment.
        tree=ast.parse(Path('main.py').read_text())
        names=set(quiz.QuizGenerationDependencies.__annotations__)-{'client','resolve_learning_scope'}
        names.update({'HARD_QUIZ_SPEC'})
        nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in names) or
            (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets))]
        ns={'re': re};exec(compile(ast.Module(body=nodes,type_ignores=[]),'rules','exec'),ns)
        self.dependencies=quiz.QuizGenerationDependencies(**{name:(self.client if name=='client' else self.resolve if name=='resolve_learning_scope' else ns[name]) for name in quiz.QuizGenerationDependencies.__annotations__})
        self.patches=[patch('builtins.print'),patch.object(quiz.cost,'call',side_effect=lambda fn,**kw:fn(**{k:v for k,v in kw.items() if not k.startswith('cost_')})),patch.object(quiz.cost,'bind_call',side_effect=lambda fn,**kw:fn)]
        for p in self.patches:p.start();self.addCleanup(p.stop)
    def respond(self,payload): self.provider.return_value=NS(choices=[NS(message=NS(content=json.dumps(payload)))])

    def test_quiz_preparation_preserves_sources_without_publishing(self):
        self.respond({'questions':[self.question]})
        result=asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},self.db,self.dependencies,'run'))
        q=result.questions[0]
        self.assertEqual(q['options'][q['correct_answer']],'Alpha')
        self.assertEqual(q['source_chunk_ids'],['1']);self.assertEqual(q['source_page'],5)
        self.assertEqual(q['actual_style'],'exam');self.assertEqual(q['topic_id'],'t')
        self.assertNotIn('id',q);self.assertNotIn('quiz_id',q)
        self.assertEqual(self.provider.call_count,1)
        self.client.embeddings.create.assert_not_called()

    def test_quiz_does_not_depend_on_unused_embedding_request(self):
        self.client.embeddings.create.side_effect = RuntimeError('Embedding provider unavailable')
        self.respond({'questions':[self.question]})
        result=asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},self.db,self.dependencies,'run'))
        self.assertEqual(len(result.questions),1)
        self.client.embeddings.create.assert_not_called()

    def test_invalid_quiz_sources_fail_without_writes(self):
        self.question['source_chunk_ids']=['foreign'];self.respond({'questions':[self.question]})
        with self.assertRaises(HTTPException) as error:
            asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},self.db,self.dependencies,'run'))
        self.assertEqual(error.exception.status_code,503)
        self.assertLessEqual(self.provider.call_count,3)

    def test_ownership_denial_never_calls_provider(self):
        with self.assertRaises(HTTPException) as error:
            asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},ReadOnlyDB(False),self.dependencies,'run'))
        self.assertEqual(error.exception.status_code,403);self.provider.assert_not_called()

    def test_flashcard_preparation_retains_evidence(self):
        self.respond({'flashcards':[{'question':'What is Alpha?','answer':'The defined mechanism.','chunk_id':'CH-0'}]})
        result=asyncio.run(cards.prepare_flashcards('p',{'num_cards':1},{'id':'u'},self.db,client=self.client,resolve_learning_scope=self.resolve))
        self.assertEqual(result[0]['source_chunk_ids'],[1]);self.assertEqual(result[0]['source_page'],5)
        self.assertEqual(result[0]['topic_id'],'t');self.assertNotIn('id',result[0])

    def test_flashcard_invalid_sources_never_publish_partial_deck(self):
        self.respond({'flashcards':[{'question':'Q?','answer':'A','chunk_id':'unknown'}]})
        with self.assertRaises(HTTPException) as error:
            asyncio.run(cards.prepare_flashcards('p',{'num_cards':1},{'id':'u'},self.db,client=self.client,resolve_learning_scope=self.resolve))
        self.assertEqual(error.exception.status_code,503);self.assertEqual(self.provider.call_count,3)

    def test_flashcard_invalid_count_never_calls_provider(self):
        with self.assertRaises(HTTPException):
            asyncio.run(cards.prepare_flashcards('p',{'num_cards':0},{'id':'u'},self.db,client=self.client,resolve_learning_scope=self.resolve))
        self.provider.assert_not_called()

class PartialInventoryTests(GenerationServiceTests):
    def test_partial_quiz_only_when_explicitly_enabled(self):
        self.request.num_questions=2
        self.respond({'questions':[self.question]})
        with self.assertRaises(HTTPException):
            asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},self.db,self.dependencies,'strict'))
        result=asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},self.db,self.dependencies,'background',allow_partial=True))
        self.assertEqual(len(result.questions),1)
        q=result.questions[0]
        self.assertEqual(q['options'][q['correct_answer']], 'Alpha')
        self.assertTrue(q['explanation'])
        self.assertEqual(q['source_chunk_ids'], ['1'])

    def test_partial_flashcards_only_when_explicitly_enabled(self):
        self.respond({'flashcards':[{'question':'What is Alpha?','answer':'The defined mechanism.','chunk_id':'CH-0'},
                                    {'question':'Unsupported?', 'answer':'No', 'chunk_id':'foreign'}]})
        with self.assertRaises(HTTPException):
            asyncio.run(cards.prepare_flashcards('p',{'num_cards':2},{'id':'u'},self.db,client=self.client,resolve_learning_scope=self.resolve))
        result=asyncio.run(cards.prepare_flashcards('p',{'num_cards':2},{'id':'u'},self.db,client=self.client,resolve_learning_scope=self.resolve,allow_partial=True))
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['source_chunk_ids'],[1])

    def test_partial_mode_does_not_accept_invalid_quiz_sources(self):
        self.question['source_chunk_ids']=['foreign']
        self.respond({'questions':[self.question]})
        with self.assertRaises(HTTPException):
            asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},self.db,self.dependencies,'background',allow_partial=True))

    def test_partial_mode_does_not_accept_empty_flashcards(self):
        self.respond({'flashcards':[{'question':'Q?', 'answer':'', 'chunk_id':'CH-0'}]})
        with self.assertRaises(HTTPException):
            asyncio.run(cards.prepare_flashcards('p',{'num_cards':1},{'id':'u'},self.db,client=self.client,resolve_learning_scope=self.resolve,allow_partial=True))

class FinalPreparationTests(unittest.TestCase):
    def test_key_and_evidence_survive_shuffle_without_mutating_input(self):
        q=dict(question='Q',options=['a','b'],correct=0,explanation='Evidence',source_chunk_ids=['1'],reasoning={'conclusion_index':0,'premises':[{'quote':'source'}]})
        original=copy.deepcopy(q)
        with patch('quiz_options.random.shuffle',side_effect=lambda order:order.reverse()):
            result=asyncio.run(prepare_quiz_questions([q],1,AsyncMock()))[0]
        self.assertEqual(q,original);self.assertEqual(result['correct_answer'],1)
        self.assertEqual(result['reasoning']['conclusion_index'],1)
        self.assertEqual(result['reasoning']['premises'],q['reasoning']['premises'])
    def test_missing_explanation_must_be_repaired(self):
        q=dict(question='Q',options=['a','b'],correct=0,reasoning={'premises':[]})
        repair=AsyncMock(return_value='Repaired explanation')
        result=asyncio.run(prepare_quiz_questions([q],1,repair))
        self.assertEqual(result[0]['explanation'],'Repaired explanation');repair.assert_awaited_once()
    def test_failed_repair_does_not_return_ready_material(self):
        q=dict(question='Q',options=['a','b'],correct=0)
        with self.assertRaises(ValueError):asyncio.run(prepare_quiz_questions([q],1,AsyncMock(return_value='')))
        self.assertNotIn('correct_answer',q)

class QuotaPropagationTests(GenerationServiceTests):
    def test_quota_stops_before_refill(self):
        from generation_failures import ProviderQuotaExhausted
        error=RuntimeError('No credits');error.body={'error':{'code':'credit_balance_exhausted'}}
        self.provider.side_effect=error
        with self.assertRaises(ProviderQuotaExhausted):
            asyncio.run(quiz.prepare_quiz('p',self.request,{'id':'u'},self.db,self.dependencies,'quota'))
        self.assertEqual(self.provider.call_count,1)
