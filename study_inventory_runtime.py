"""Lease management and background batch execution. No FastAPI BackgroundTasks."""
import asyncio
import contextlib
import os
import uuid
from fastapi import HTTPException
import study_inventory as inv
from generation_diagnostics import log_inventory_failure
from generation_failures import ProviderQuotaExhausted, raise_if_quota_exhausted


@contextlib.asynccontextmanager
async def heartbeat(sessions, job, request_id=None):
    async def renew():
        while True:
            await asyncio.sleep(30)
            with sessions() as db:
                count=inv.execute(db,"UPDATE study_generation_jobs SET lease_until=now()+interval '3 minutes' WHERE id=:id AND fencing_token=:token AND status='running' AND lease_until>now()",id=job['id'],token=job['fencing_token']).rowcount
                if not count:return
                if request_id:
                    inv.execute(db,"UPDATE study_material_requests SET lease_until=now()+interval '3 minutes' WHERE id=:id AND status='running'",id=request_id)
                    inv.execute(db,"UPDATE study_inventory_items SET reserved_until=now()+interval '3 minutes' WHERE reservation_request_id=:id AND state='reserved'",id=request_id)
                db.commit()
    task=asyncio.create_task(renew())
    try:yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):await task


async def background_once(sessions, resolve_scope, generate, owner=None):
    """One fair, bounded lot. Returning yields the worker to other pools/users."""
    with sessions() as db:
        job=inv.claim(db,owner or str(uuid.uuid4()));db.commit()
    if not job:return False
    slots=[]
    pool=None
    try:
        with sessions() as db:
            pool=inv.lock_pool(db,job['pool_id']);db.commit()
        scope=resolve_scope(str(pool['project_id']),[],limit=80,balance_topics=True)
        with sessions() as db:
            inv.lock_pool(db,pool['id']);inv.check_job(db,job)
            stock=inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:id AND state IN ('available','reserved')",id=pool['id']).scalar()
            needed=max(0,pool['target_count']-stock)
            slots=inv.plan(db,pool,scope['topics'],min(10,needed))
            if not needed:
                reserved=inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:id AND state='reserved'",id=pool['id']).scalar()
                inv.execute(db,"UPDATE study_generation_jobs SET status=:status,run_after=now()+interval '15 seconds',lease_until=NULL,updated_at=now() WHERE id=:id",status='retry_wait' if reserved else 'completed',id=job['id']);db.commit();return True
            if not slots:raise HTTPException(422,'No eligible study topics')
            inv.add_slots(db,job,pool,slots)
            snapshot=inv.source_snapshot(db,pool['project_id'],[c['chunk_id'] for c in scope['chunks']])
            db.commit()
        async with heartbeat(sessions,job):
            items=await generate(pool,slots,scope)
        with sessions() as db:
            inv.lock_pool(db,pool['id']);inv.check_job(db,job)
            current=inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:id AND state IN ('available','reserved')",id=pool['id']).scalar()
            room=max(0,pool['target_count']-current)
            ids=inv.store_items(db,pool,items[:room],snapshot,job,slots)
            if room and not ids:raise HTTPException(422,'No new approved material')
            inv.execute(db,"UPDATE study_generation_job_slots SET state='completed' WHERE job_id=:id AND state='running'",id=job['id'])
            inv.notify_ready(db,pool)
            stock=inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:id AND state IN ('available','reserved')",id=pool['id']).scalar()
            reserved=inv.execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:id AND state='reserved'",id=pool['id']).scalar()
            inv.execute(db,"UPDATE study_generation_jobs SET status=:status,attempts=0,lease_owner=NULL,lease_until=NULL,updated_at=now() WHERE id=:id",status='completed' if stock>=pool['target_count'] and not reserved else 'queued',id=job['id'])
            db.commit()
    except Exception as error:
        try:raise_if_quota_exhausted(error)
        except ProviderQuotaExhausted as quota:error=quota
        with sessions() as db:
            try:
                inv.lock_pool(db,job['pool_id']);inv.check_job(db,job)
            except HTTPException:return True  # Deleted project, changed settings, or superseded worker.
            attempts=job['attempts']+1
            permanent=isinstance(error,ProviderQuotaExhausted) or attempts>=3
            code='provider_quota_exhausted' if isinstance(error,ProviderQuotaExhausted) else type(error).__name__
            inv.execute(db,"UPDATE study_generation_job_slots SET state='failed' WHERE job_id=:id AND state='running'",id=job['id'])
            for slot in slots:
                inv.execute(db,"UPDATE study_inventory_topic_progress SET consecutive_failures=consecutive_failures+1,retry_after=now()+interval '5 minutes' WHERE pool_id=:p AND topic_id=:t",p=job['pool_id'],t=slot['topic_id'])
            inv.execute(db,"UPDATE study_generation_jobs SET status=:status,attempts=:n,error_code=:e,run_after=now()+interval '1 minute',lease_until=NULL,updated_at=now() WHERE id=:id",status='failed' if permanent else 'retry_wait',n=attempts,e=code,id=job['id'])
            db.commit()
        print('STUDY_INVENTORY_JOB_FAILED',str(job['id']),code)
        log_inventory_failure(error,job,attempts,permanent,pool['activity'] if pool else None)
    return True
