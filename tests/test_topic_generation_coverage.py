import unittest
from sqlalchemy import create_engine, text
from topic_generation_coverage import (source_topic_id, load_generation_coverage,
                                       plan_topic_slots, missing_topic_groups)


class CoverageTests(unittest.TestCase):
    def test_round_robin_balanced_style_and_missing_slots(self):
        topics = [dict(id=str(i), topic='Same name') for i in range(4)]
        plan = plan_topic_slots(topics, 10, {}, 'balanced')
        from collections import Counter
        self.assertEqual(sorted(Counter(s['topic_id'] for s in plan).values()), [2, 2, 3, 3])
        self.assertEqual(Counter(s['style'] for s in plan), {'exam': 5, 'reasoning': 5})
        self.assertEqual(len({s['topic_id'] for s in plan[:4]}), 4)
        accepted = [{'_coverage_slot': s['slot']} for s in plan if s['slot'] != 7]
        self.assertEqual(missing_topic_groups(plan, accepted), [[plan[7]]])

    def test_fifty_topics_twenty_questions_eventually_include_every_topic(self):
        topics = [dict(id=str(i), topic=f'Topic {i}') for i in range(50)]
        coverage = {}
        selected = set()
        for _ in range(3):
            plan = plan_topic_slots(topics, 20, coverage, 'reasoning')
            for slot in plan:
                tid = slot['topic_id']
                selected.add(tid)
                coverage.setdefault(tid, {'generated_count': 0})['generated_count'] += 1
        self.assertEqual(selected, {str(i) for i in range(50)})

    def test_identity_requires_unambiguous_cited_sources(self):
        chunks = [dict(chunk_id='1', topic='Same name', topic_id='a'),
                  dict(chunk_id='2', topic='Same name', topic_id='b')]
        q = dict(topic='Same name', topic_id='invented', source_chunk_ids=['1'])
        self.assertEqual(source_topic_id(q, chunks), 'a')
        for citations in ([], ['unknown'], ['1', '2']):
            q['source_chunk_ids'] = citations
            self.assertIsNone(source_topic_id(q, chunks))

    def test_counts_only_saved_scoped_identified_material(self):
        engine = create_engine('sqlite://')
        with engine.begin() as db:
            for statement in (
                'CREATE TABLE topics (id TEXT, project_id TEXT)',
                'CREATE TABLE quizzes (id TEXT, user_id TEXT, project_id TEXT, created_at TEXT)',
                'CREATE TABLE quiz_questions (quiz_id TEXT, topic_id TEXT)',
                'CREATE TABLE flashcards (user_id TEXT, project_id TEXT, topic_id TEXT, created_at TEXT)',
                "INSERT INTO topics VALUES ('a','p'),('b','p'),('foreign','other')",
                "INSERT INTO quizzes VALUES ('q','u','p','2026-12-10'),('other-user','v','p','2026-12-11'),('other-project','u','other','2026-12-12')",
                "INSERT INTO quiz_questions VALUES ('q','a'),('q','a'),('q',NULL),('q','foreign'),('other-user','a'),('other-project','a')",
                "INSERT INTO flashcards VALUES ('u','p','b','2026-12-09'),('v','p','b','2026-12-10'),('u','other','b','2026-12-10'),('u','p',NULL,'2026-12-10')",
            ):
                db.execute(text(statement))
            quiz = load_generation_coverage(db, 'u', 'p', ['a','b','foreign'], 'quiz')
            self.assertEqual(quiz, {'a': {'generated_count': 2, 'last_generated_at': '2026-12-10'}})
            cards = load_generation_coverage(db, 'u', 'p', ['a','b'], 'flashcards')
            self.assertEqual(cards, {'b': {'generated_count': 1, 'last_generated_at': '2026-12-09'}})
            self.assertEqual(load_generation_coverage(db, 'u', 'p', [], 'quiz'), {})
            self.assertEqual(load_generation_coverage(db, 'u', 'p', ['b'], 'quiz'), {})
            with self.assertRaises(ValueError):
                load_generation_coverage(db, 'u', 'p', ['a'], 'invalid')
        engine.dispose()
