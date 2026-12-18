"""Opt-in PostgreSQL contract tests. Creates and drops ONLY its own temporary DB.

DOUNO_TEST_PG_PORT=55439 venv/bin/python -m unittest tests.test_study_inventory_migration
Never reads DATABASE_URL or .env; connects only to 127.0.0.1.
"""
import os
from pathlib import Path
import unittest
import uuid
import psycopg2
from psycopg2 import sql

PORT = os.environ.get('DOUNO_TEST_PG_PORT')
U, U2, P, P2, T, T2, M, M2, POOL, FP = [str(uuid.uuid4()) for _ in range(10)]

@unittest.skipUnless(PORT, 'Set DOUNO_TEST_PG_PORT for disposable local PostgreSQL tests')
class InventoryMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.admin = psycopg2.connect(host='127.0.0.1', port=PORT, dbname='postgres')
        cls.admin.autocommit = True
        cls.name = 'douno_inventory_test_' + uuid.uuid4().hex
        with cls.admin.cursor() as c:
            for role in ('anon', 'authenticated'):
                c.execute('SELECT 1 FROM pg_roles WHERE rolname=%s', (role,))
                if not c.fetchone(): c.execute(sql.SQL('CREATE ROLE {} NOLOGIN').format(sql.Identifier(role)))
            c.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(cls.name)))
        cls.db = psycopg2.connect(host='127.0.0.1', port=PORT, dbname=cls.name)
        cls.addClassCleanup(cls.cleanup)
        with cls.db.cursor() as c:
            # Minimal existing-schema fixture matches checked-in schema types.
            c.execute('''
            CREATE TABLE projects(id uuid PRIMARY KEY,user_id uuid,study_mode text DEFAULT 'learning');
            CREATE TABLE study_modules(id uuid PRIMARY KEY,project_id uuid REFERENCES projects ON DELETE CASCADE,accepted_for_study boolean DEFAULT true);
            CREATE TABLE topics(id uuid PRIMARY KEY,project_id uuid REFERENCES projects ON DELETE CASCADE,module_id uuid);
            CREATE TABLE documents(id text PRIMARY KEY,project_id uuid REFERENCES projects ON DELETE CASCADE);
            CREATE TABLE chunks(id bigint PRIMARY KEY,project_id uuid REFERENCES projects ON DELETE CASCADE,
                document_id text,chunk_text text,chunk_role text,page integer,doc_title text DEFAULT 'source.pdf');
            CREATE TABLE quizzes(id uuid PRIMARY KEY,project_id uuid REFERENCES projects ON DELETE CASCADE,user_id uuid,created_at timestamptz DEFAULT now(),num_questions integer,difficulty text,question_style text);
            CREATE TABLE quiz_questions(id uuid PRIMARY KEY DEFAULT gen_random_uuid(),quiz_id uuid REFERENCES quizzes ON DELETE CASCADE,topic_id uuid,question text,correct_answer integer,options jsonb,explanation text,explanation_long text,source_document text,source_page text,topic text,question_order integer);
            CREATE TABLE flashcards(id uuid PRIMARY KEY DEFAULT gen_random_uuid(),project_id uuid REFERENCES projects ON DELETE CASCADE,user_id uuid,topic_id uuid,created_at timestamptz DEFAULT now(),question text,answer text,topic text);
            ''')
        cls.db.commit()
        migration = Path('migrations/20261216_study_inventory.sql').read_text()
        with cls.db.cursor() as c:
            c.execute(migration)
            c.execute(migration)  # rerunnable after success
            c.execute('INSERT INTO projects(id,user_id) VALUES (%s,%s),(%s,%s)', (P,U,P2,U2))
            c.execute('INSERT INTO topics(id,project_id) VALUES (%s,%s),(%s,%s)', (T,P,T2,P2))
            c.execute('INSERT INTO study_modules(id,project_id) VALUES (%s,%s),(%s,%s)', (M,P,M2,P2))
            c.execute("INSERT INTO documents VALUES ('doc',%s),('other',%s)",(P,P))
            c.execute("INSERT INTO chunks(id,project_id,document_id,chunk_text,chunk_role) VALUES (1,%s,'doc','Text','teaching')",(P,))
            c.execute("INSERT INTO study_inventory_pools(id,user_id,project_id,activity,language,difficulty,style) VALUES (%s,%s,%s,'quiz','English','medium','balanced')", (POOL,U,P))
            c.execute("INSERT INTO study_inventory_pools(id,user_id,project_id,activity,language) VALUES (%s,%s,%s,'flashcards','English')",(FP,U,P))
        cls.db.commit()

    @classmethod
    def cleanup(cls):
        cls.db.close()
        with cls.admin.cursor() as c:
            c.execute(sql.SQL('DROP DATABASE {} WITH (FORCE)').format(sql.Identifier(cls.name)))
        cls.admin.close()

    def setUp(self): self.c = self.db.cursor()
    def tearDown(self): self.db.rollback(); self.c.close()
    def item(self, pool=POOL, project=P, topic=T, style='exam', fingerprint=None):
        self.c.execute('''INSERT INTO study_inventory_items(pool_id,project_id,topic_id,actual_style,
            payload,content_fingerprint,source_revision,generator_version,validator_version)
            VALUES (%s,%s,%s,%s,'{}',%s,'r1','g1','v1') RETURNING id''',
            (pool,project,topic,style,fingerprint or uuid.uuid4().hex))
        return self.c.fetchone()[0]
    def rejects(self, fn):
        self.c.execute('SAVEPOINT rejection')
        with self.assertRaises(psycopg2.IntegrityError): fn()
        self.c.execute('ROLLBACK TO SAVEPOINT rejection')

    def test_defaults_disabled_and_empty(self):
        self.c.execute('SELECT target_count,low_watermark,auto_refill_enabled FROM study_inventory_pools')
        self.assertEqual(self.c.fetchall(), [(100,30,False)]*2)
        self.c.execute('SELECT count(*) FROM study_generation_jobs'); self.assertEqual(self.c.fetchone()[0],0)

    def test_owner_and_topic_scope(self):
        self.rejects(lambda:self.c.execute("INSERT INTO study_inventory_pools(user_id,project_id,activity,language) VALUES (%s,%s,'flashcards','Italian')",(U2,P)))
        self.rejects(lambda:self.item(topic=T2))
        self.rejects(lambda:self.item(project=P2))

    def test_quiz_flashcards_styles_are_separate(self):
        self.item(pool=FP,style=None)
        self.rejects(lambda:self.item(pool=FP,style='exam'))
        self.rejects(lambda:self.item(style=None))
        self.item(style='reasoning')

    def test_profile_uniqueness_and_active_pool(self):
        self.rejects(lambda:self.c.execute("INSERT INTO study_inventory_pools(user_id,project_id,activity,language) VALUES (%s,%s,'flashcards','English')",(U,P)))
        self.c.execute('UPDATE study_inventory_pools SET auto_refill_enabled=true WHERE id=%s',(POOL,))
        self.rejects(lambda:self.c.execute("INSERT INTO study_inventory_pools(user_id,project_id,activity,language,difficulty,style,auto_refill_enabled) VALUES (%s,%s,'quiz','Italian','hard','exam',true)",(U,P)))

    def test_duplicate_items_and_reservation_state(self):
        self.item(fingerprint='same'); self.rejects(lambda:self.item(fingerprint='same'))
        i=self.item()
        self.rejects(lambda:self.c.execute("UPDATE study_inventory_items SET state='reserved' WHERE id=%s",(i,)))
        self.rejects(lambda:self.c.execute("UPDATE study_inventory_items SET state='consumed' WHERE id=%s",(i,)))

    def test_single_refill_job_and_profile_scope(self):
        self.c.execute("INSERT INTO study_generation_jobs(pool_id,kind,preferences_revision) VALUES (%s,'initial',1)",(POOL,))
        self.rejects(lambda:self.c.execute("INSERT INTO study_generation_jobs(pool_id,kind,preferences_revision) VALUES (%s,'refill',1)",(POOL,)))
        self.c.execute("INSERT INTO study_generation_jobs(pool_id,kind,preferences_revision) VALUES (%s,'refill',1)",(FP,))

    def test_idempotent_request_identity(self):
        query="INSERT INTO study_material_requests(user_id,project_id,activity,pool_id,idempotency_key,request_hash,scope_snapshot,requested_count) VALUES (%s,%s,'quiz',%s,'key','hash','{}',20)"
        self.c.execute(query,(U,P,POOL))
        self.rejects(lambda:self.c.execute(query,(U,P,POOL)))
        self.rejects(lambda:self.c.execute(query,(U,P,FP)))

    def source(self, item, document='doc'):
        self.c.execute("INSERT INTO study_inventory_item_sources(item_id,project_id,chunk_id,document_id,source_revision) VALUES (%s,%s,1,%s,'r1')",(item,P,document))

    def test_source_document_and_invalidation(self):
        i=self.item(); self.rejects(lambda:self.source(i,'other')); self.source(i)
        self.c.execute("UPDATE chunks SET chunk_text='Changed' WHERE id=1")
        self.c.execute('SELECT state FROM study_inventory_items WHERE id=%s',(i,));self.assertEqual(self.c.fetchone()[0],'invalidated')

    def test_source_deletion_invalidates_available_item(self):
        i=self.item();self.source(i);self.c.execute('DELETE FROM chunks WHERE id=1')
        self.c.execute('SELECT state FROM study_inventory_items WHERE id=%s',(i,));self.assertEqual(self.c.fetchone()[0],'invalidated')

    def test_wrong_activity_cannot_publish(self):
        i=self.item()
        self.rejects(lambda:self.c.execute('INSERT INTO flashcards(project_id,user_id,inventory_item_id) VALUES (%s,%s,%s)',(P,U,i)))
        q=str(uuid.uuid4());self.c.execute('INSERT INTO quizzes(id,project_id,user_id) VALUES (%s,%s,%s)',(q,P,U))
        self.c.execute('INSERT INTO quiz_questions(quiz_id,inventory_item_id) VALUES (%s,%s)',(q,i))
        self.rejects(lambda:self.c.execute('INSERT INTO quiz_questions(quiz_id,inventory_item_id) VALUES (%s,%s)',(q,i)))

    def test_client_roles_cannot_read_answers(self):
        self.c.execute("SELECT relname,relrowsecurity FROM pg_class WHERE relname IN ('study_inventory_items','study_generation_jobs')")
        self.assertTrue(all(row[1] for row in self.c.fetchall()))
        for role in ('anon','authenticated'):
            self.c.execute("SELECT has_table_privilege(%s,'study_inventory_items','SELECT')",(role,));self.assertFalse(self.c.fetchone()[0])

    def test_project_delete_cascades_without_blocking(self):
        i=self.item();self.source(i)
        self.c.execute('DELETE FROM projects WHERE id=%s',(P,))
        self.c.execute('SELECT count(*) FROM study_inventory_items');self.assertEqual(self.c.fetchone()[0],0)
