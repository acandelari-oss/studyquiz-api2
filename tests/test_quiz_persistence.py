import copy
import json
import unittest
from unittest.mock import Mock

from sqlalchemy import create_engine, text
from quiz_persistence import insert_quiz_questions


def question(index):
    return dict(question=f"Domanda {index}: l'élève?", correct_answer=1,
                options=['no', 'sì'], explanation='Perché', explanation_long='Dettaglio',
                source_document='fonte.pdf', source_page=3, topic='Argomento', topic_id='topic-1')


class QuizPersistenceTests(unittest.TestCase):
    def test_single_request_preserves_every_field_and_returned_order(self):
        for count in (5, 10, 20):
            with self.subTest(count=count):
                questions = [question(i) for i in range(count)]
                before = copy.deepcopy(questions)
                db = Mock()
                db.execute.return_value.fetchall.return_value = [(100+i, i) for i in reversed(range(count))]
                mapping = insert_quiz_questions(db, 'quiz', questions, count)
                db.execute.assert_called_once()
                sql, params = db.execute.call_args.args
                self.assertNotIn(questions[0]['question'], str(sql))
                for i, q in enumerate(questions):
                    self.assertEqual(mapping[i], str(100+i))
                    for field, value in q.items():
                        actual = params[f'{field}_{i}']
                        self.assertEqual(json.loads(actual) if field == 'options' else actual, value)
                    self.assertEqual(params[f'question_order_{i}'], i)
                    self.assertEqual(params[f'quiz_id_{i}'], 'quiz')
                self.assertEqual(questions, before)
                db.commit.assert_not_called()

    def test_invalid_returned_mapping_fails(self):
        for rows in ([], [(1, 0)], [(1, 0), (2, 0)], [(1, 0), (1, 1)],
                     [(1, 0), (2, 2)], [(None, 0), (2, 1)], [(1, '0'), (2, 1)]):
            with self.subTest(rows=rows):
                db = Mock()
                db.execute.return_value.fetchall.return_value = rows
                with self.assertRaises(ValueError):
                    insert_quiz_questions(db, 'quiz', [question(0), question(1)], 2)
                db.commit.assert_not_called()

    def test_input_count_checked_before_query(self):
        db = Mock()
        with self.assertRaises(ValueError):
            insert_quiz_questions(db, 'quiz', [question(0)], 2)
        db.execute.assert_not_called()

    def test_real_sql_commit_and_rollback(self):
        engine = create_engine('sqlite://')
        with engine.begin() as conn:
            conn.execute(text('CREATE TABLE quizzes (id TEXT PRIMARY KEY)'))
            conn.execute(text('''CREATE TABLE quiz_questions (
                id INTEGER PRIMARY KEY, quiz_id TEXT, question TEXT NOT NULL,
                correct_answer INTEGER, options TEXT, explanation TEXT,
                explanation_long TEXT, source_document TEXT, source_page INTEGER,
                topic TEXT, topic_id TEXT, question_order INTEGER)'''))
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO quizzes VALUES ('good')"))
            mapping = insert_quiz_questions(conn, 'good', [question(i) for i in range(20)], 20)
            self.assertEqual(len(mapping), 20)
        for fail_after_insert in (False, True):
            with self.assertRaises(Exception):
                with engine.begin() as conn:
                    conn.execute(text("INSERT INTO quizzes VALUES ('failed')"))
                    questions = [question(0), question(1)]
                    if not fail_after_insert:
                        questions[1]['question'] = None
                    insert_quiz_questions(conn, 'failed', questions, 2)
                    raise ValueError('Simulated verification failure')
            with engine.connect() as conn:
                self.assertEqual(conn.execute(text('SELECT count(*) FROM quizzes')).scalar(), 1)
                self.assertEqual(conn.execute(text('SELECT count(*) FROM quiz_questions')).scalar(), 20)
                row = conn.execute(text('SELECT options, correct_answer, source_document FROM quiz_questions WHERE question_order=0')).one()
                self.assertEqual(json.loads(row[0])[row[1]], 'sì')
                self.assertEqual(row[2], 'fonte.pdf')
        engine.dispose()
