"""Opt-in end-to-end inventory transactions against a disposable local PostgreSQL."""
import asyncio
import json
import uuid
from unittest.mock import patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi import HTTPException
from tests.test_study_inventory_migration import InventoryMigrationTests, PORT, P, U, T, POOL, FP
import study_inventory as inv
from study_inventory_runtime import background_once
from study_inventory_requests import fulfill
from generation_failures import ProviderQuotaExhausted

class InventoryRuntimeTests(InventoryMigrationTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine=create_engine(f'postgresql+psycopg2://127.0.0.1:{PORT}/{cls.name}')
        cls.sessions=sessionmaker(bind=cls.engine)
        cls.addClassCleanup(cls.engine.dispose)

    def setUp(self):
        super().setUp()
        self.sequence=0
        self.scope={'topics':[{'id':T,'topic':'Topic'}],'chunks':[{'chunk_id':1,'topic_id':T,'topic':'Topic','chunk_text':'Text'}], 'scope_type':'project','chunk_count':1,'topic_map':{}}
    def tearDown(self):
        super().tearDown()
        with self.sessions() as db:
            inv.execute(db,'TRUNCATE study_material_requests,study_generation_jobs,study_inventory_items,study_inventory_topic_progress,study_material_notifications,study_material_preferences CASCADE')
            inv.execute(db,'UPDATE study_inventory_pools SET auto_refill_enabled=false,readiness_notified_at=NULL');db.commit()
    def resolve(self,*args,**kwargs):return self.scope
    async def generate(self,pool,slots,scope):
        result=[]
        for slot in slots:
            self.sequence+=1
            result.append(dict(question=f'Question {self.sequence} {uuid.uuid4()}',options=['A','B'],correct_answer=0,
                explanation='Source explanation',answer='Answer',topic='Topic',topic_id=slot['topic_id'],actual_style=slot['style'],source_chunk_ids=['1']))
        return result
    def publish(self,db,pool,picked):
        return {'ids':[str(i['id']) for i in picked],'count':len(picked)}
    def pool(self,db):return inv.get_pool(db,P,U,'quiz','English','medium','balanced')
    def activate(self):
        with self.sessions() as db:
            inv.preferences(db,P,U,dict(quiz_difficulty='medium',quiz_style='balanced',quiz_language='English',flashcard_language='English'));db.commit()
    def stock(self,n):
        with self.sessions() as db:
            pool=self.pool(db);slots=inv.plan(db,pool,self.scope['topics'],n)
            items=asyncio.run(self.generate(pool,slots,self.scope))
            snapshot=inv.source_snapshot(db,P,[1]);inv.store_items(db,pool,items,snapshot);db.commit()
    def request(self,n,key=None,generator=None):
        return asyncio.run(fulfill(self.sessions,P,U,'quiz',{'language':'English','difficulty':'medium','style':'balanced'},n,[],key or str(uuid.uuid4()),self.resolve,generator or self.generate,self.publish))

    def test_complete_hit_never_generates_and_request_replay_is_identical(self):
        self.stock(10)
        async def fail(*args):raise AssertionError('Provider must not be called')
        first=self.request(4,'repeat',fail);second=self.request(4,'repeat',fail)
        self.assertEqual(first,second)
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='consumed'").scalar(),4)

    def test_mixed_inventory_generates_only_missing_slots(self):
        self.stock(2);counts=[]
        async def generate(pool,slots,scope):
            counts.append(len(slots));return await self.generate(pool,slots,scope)
        result=self.request(6,generator=generate)
        self.assertEqual(result['count'],6);self.assertEqual(counts,[4])

    def test_generation_failure_releases_reservations(self):
        self.stock(2)
        async def fail(*args):raise ProviderQuotaExhausted()
        with self.assertRaises(ProviderQuotaExhausted):self.request(6,generator=fail)
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='available'").scalar(),2)
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='consumed'").scalar(),0)

    def test_threshold_31_does_not_enqueue_30_does(self):
        self.stock(31)
        with self.sessions() as db:
            inv.execute(db,'UPDATE study_inventory_pools SET auto_refill_enabled=true WHERE id=:id',id=POOL)
            inv.enqueue(db,POOL)
            self.assertEqual(inv.execute(db,'SELECT count(*) FROM study_generation_jobs').scalar(),0)
            inv.execute(db,"UPDATE study_inventory_items SET state='invalidated' WHERE id=(SELECT id FROM study_inventory_items LIMIT 1)")
            inv.enqueue(db,POOL);inv.enqueue(db,POOL)
            self.assertEqual(inv.execute(db,'SELECT count(*) FROM study_generation_jobs').scalar(),1)
            db.commit()

    def test_worker_progressive_fill_notifications_and_separate_pools(self):
        self.activate()
        for _ in range(20):asyncio.run(background_once(self.sessions,self.resolve,self.generate,'test-worker'))
        with self.sessions() as db:
            rows=inv.execute(db,"SELECT pool_id,count(*) FROM study_inventory_items WHERE state='available' GROUP BY pool_id").fetchall()
            self.assertEqual(sorted(n for _,n in rows),[100,100])
            self.assertEqual(inv.execute(db,'SELECT count(*) FROM study_material_notifications').scalar(),1)
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_generation_jobs WHERE status='completed'").scalar(),2)

    def test_worker_quota_failure_does_not_retry(self):
        self.activate()
        async def fail(*args):raise ProviderQuotaExhausted()
        asyncio.run(background_once(self.sessions,self.resolve,fail,'test-worker'))
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_generation_jobs WHERE status='failed' AND error_code='provider_quota_exhausted'").scalar(),1)

    def test_stale_worker_cannot_write_after_preferences_change(self):
        self.activate()
        with self.sessions() as db:
            job=inv.claim(db,'old');db.commit()
        with self.sessions() as db:
            inv.execute(db,"UPDATE study_generation_jobs SET lease_until=now()-interval '1 second' WHERE id=:id",id=job['id']);db.commit()
        with self.sessions() as db:
            inv.reclaim(db);db.commit()
        with self.sessions() as db:
            with self.assertRaises(HTTPException):inv.check_job(db,job)

    def test_round_robin_continues_across_batches(self):
        with self.sessions() as db:
            topics=[]
            for i in range(40):
                identifier=str(uuid.uuid4());inv.execute(db,'INSERT INTO topics(id,project_id) VALUES (:id,:p)',id=identifier,p=P);topics.append({'id':identifier,'topic':f'T{i}'})
            pool=self.pool(db);slots=inv.plan(db,pool,topics,100)
            counts={t['id']:0 for t in topics}
            for s in slots:counts[s['topic_id']]+=1
            for tid,n in counts.items():inv.execute(db,'UPDATE study_inventory_topic_progress SET produced_count=:n WHERE pool_id=:p AND topic_id=:t',n=n,p=POOL,t=tid)
            next_slots=inv.plan(db,pool,topics,20)
            self.assertEqual({s['topic_id'] for s in next_slots},{t for t,n in counts.items() if n==2})
            db.rollback()

    def test_two_concurrent_requests_never_consume_same_items(self):
        from concurrent.futures import ThreadPoolExecutor
        self.stock(20)
        with ThreadPoolExecutor(max_workers=2) as executor:
            a=executor.submit(self.request,10);b=executor.submit(self.request,10)
            first,second=a.result(timeout=10),b.result(timeout=10)
        self.assertFalse(set(first['ids']) & set(second['ids']))

    def test_real_quiz_publication_is_atomic_and_linked(self):
        from study_inventory_adapter import publish
        self.stock(6)
        result=asyncio.run(fulfill(self.sessions,P,U,'quiz',{'language':'English','difficulty':'medium','style':'balanced'},
            4,[],'real-publish',self.resolve,self.generate,publish))
        self.assertEqual(len(result['questions']),4)
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,'SELECT count(*) FROM quiz_questions WHERE quiz_id=:id AND inventory_item_id IS NOT NULL',id=result['quiz_id']).scalar(),4)
            inv.execute(db,'DELETE FROM quizzes WHERE id=:id',id=result['quiz_id']);db.commit()

    def test_failed_publication_returns_items_to_inventory(self):
        self.stock(4)
        def fail(db,pool,picked):raise RuntimeError('Persistence unavailable')
        with self.assertRaises(RuntimeError):
            asyncio.run(fulfill(self.sessions,P,U,'quiz',{'language':'English','difficulty':'medium','style':'balanced'},
                4,[],'failed-publish',self.resolve,self.generate,fail))
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='available'").scalar(),4)

    def test_change_quiz_preferences_preserves_flashcards(self):
        self.activate()
        with self.sessions() as db:
            flash_job=inv.execute(db,'SELECT id FROM study_generation_jobs WHERE pool_id=:p',p=FP).scalar()
            inv.preferences(db,P,U,dict(quiz_difficulty='hard',quiz_style='reasoning',quiz_language='English',flashcard_language='English'));db.commit()
            self.assertEqual(inv.execute(db,"SELECT status FROM study_generation_jobs WHERE id=:id",id=flash_job).scalar(),'queued')
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_pools WHERE activity='quiz' AND auto_refill_enabled").scalar(),1)
            inv.execute(db,"DELETE FROM study_inventory_pools WHERE id NOT IN (:q,:f)",q=POOL,f=FP);db.commit()

    def test_scope_and_balanced_mix_are_preserved(self):
        self.stock(10)
        result=self.request(5)
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='consumed' AND actual_style='exam'").scalar(),2)
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='consumed' AND actual_style='reasoning'").scalar(),3)

    def test_source_change_during_generation_cannot_publish(self):
        self.stock(2)
        async def change(pool,slots,scope):
            with self.sessions() as db:
                inv.execute(db,"UPDATE chunks SET chunk_text='Changed source' WHERE id=1");db.commit()
            return await self.generate(pool,slots,scope)
        try:
            with self.assertRaises(HTTPException):self.request(6,generator=change)
            with self.sessions() as db:
                self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='consumed'").scalar(),0)
        finally:
            with self.sessions() as db:inv.execute(db,"UPDATE chunks SET chunk_text='Text' WHERE id=1");db.commit()

    def test_real_flashcard_publication(self):
        from study_inventory_adapter import publish
        result=asyncio.run(fulfill(self.sessions,P,U,'flashcards',{'language':'English'},
            4,[],'real-cards',self.resolve,self.generate,publish))
        self.assertEqual(len(result['flashcards']),4)
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,'SELECT count(*) FROM flashcards WHERE inventory_item_id IS NOT NULL').scalar(),4)
            inv.execute(db,'DELETE FROM flashcards WHERE inventory_item_id IS NOT NULL');db.commit()

    def test_preferences_and_status_api(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from study_inventory_api import inventory_router
        app=FastAPI();app.include_router(inventory_router(self.sessions,lambda:{'id':U}))
        with patch.dict('os.environ',{'DOUNO_STUDY_INVENTORY':'1'}):
            with TestClient(app) as client:
                response=client.put(f'/projects/{P}/study-material-preferences',json=dict(quiz_difficulty='medium',quiz_style='balanced',quiz_language='English',flashcard_language='English'))
                self.assertEqual(response.status_code,200,response.text)
                state=client.get(f'/projects/{P}/study-inventory').json()
                self.assertTrue(state['enabled']);self.assertEqual(len(state['pools']),2)
                self.assertEqual(state['preferences']['quiz_style'],'balanced')
                self.assertTrue(all(p['available']==0 for p in state['pools']))
                self.assertFalse(any('payload' in p for p in state['pools']))
        with patch.dict('os.environ',{'DOUNO_STUDY_INVENTORY':'0'}):
            with TestClient(app) as client:self.assertEqual(client.get(f'/projects/{P}/study-inventory').json(),{'enabled':False})

    def test_partial_background_batch_is_saved_and_refill_continues(self):
        self.activate()
        async def partial(pool, slots, scope):
            return (await self.generate(pool, slots, scope))[:9]
        asyncio.run(background_once(self.sessions,self.resolve,partial,'partial-worker'))
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE state='available'").scalar(),9)
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_generation_jobs WHERE status='failed'").scalar(),0)
        for _ in range(21):
            asyncio.run(background_once(self.sessions,self.resolve,self.generate,'finish-worker'))
        with self.sessions() as db:
            counts=inv.execute(db,"SELECT count(*) FROM study_inventory_items GROUP BY pool_id").fetchall()
            self.assertEqual(sorted(r[0] for r in counts),[100,100])

    def test_reconfirm_preferences_resumes_failed_reserve_above_threshold(self):
        self.stock(80)
        self.activate()
        with self.sessions() as db:
            inv.execute(db,"UPDATE study_generation_jobs SET status='failed',error_code='HTTPException' WHERE pool_id=:p",p=POOL)
            db.commit()
        self.activate()
        with self.sessions() as db:
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_generation_jobs WHERE pool_id=:p AND status='queued'",p=POOL).scalar(),1)
            self.assertEqual(inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:p AND state='available'",p=POOL).scalar(),80)

    def test_readiness_notification_is_single_and_dismissed_project_wide(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from study_inventory_api import inventory_router
        self.activate()
        for _ in range(6):
            asyncio.run(background_once(self.sessions,self.resolve,self.generate,'notice-worker'))
        app=FastAPI();app.include_router(inventory_router(self.sessions,lambda:{'id':U}))
        with patch.dict('os.environ',{'DOUNO_STUDY_INVENTORY':'1'}), TestClient(app) as client:
            notices=client.get(f'/projects/{P}/study-inventory').json()['notifications']
            self.assertEqual(len(notices),1)
            self.assertEqual(client.patch(f"/projects/{P}/study-inventory/notifications/{notices[0]['id']}").status_code,200)
            with self.sessions() as db:
                for pool in inv.execute(db,'SELECT * FROM study_inventory_pools WHERE auto_refill_enabled').mappings().all():
                    inv.notify_ready(db,dict(pool))
                db.commit()
            self.assertEqual(client.get(f'/projects/{P}/study-inventory').json()['notifications'],[])
