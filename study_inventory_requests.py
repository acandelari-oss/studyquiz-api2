"""Mix ready inventory with on-demand generation, then publish atomically."""
import hashlib
import json
import uuid
from fastapi import HTTPException
import study_inventory as inv
from study_inventory_runtime import heartbeat
from generation_failures import raise_if_quota_exhausted


def clean_payload(value):
    value=dict(value)
    for key in ('reasoning','actual_style','_coverage_slot'):
        value.pop(key,None)
    return value


async def fulfill(sessions, project_id, user_id, activity, profile, count, topic_ids,
                  key, resolve_scope, generate, publish):
    if type(count) is not int or count<1 or count>100:
        raise HTTPException(422,'Choose between 1 and 100 items')
    key=key or str(uuid.uuid4())
    if not isinstance(key,str) or not 1<=len(key)<=200:raise HTTPException(422,'Invalid request key')
    spec=dict(profile,count=count,topic_ids=sorted(set(topic_ids)),activity=activity)
    request_hash=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    with sessions() as db:
        inv.owned(db,project_id,user_id)
        pool=inv.get_pool(db,project_id,user_id,activity,profile['language'],profile.get('difficulty'),profile.get('style'),create=True)
        inv.lock_pool(db,pool['id'])
        existing=inv.execute(db,'''SELECT * FROM study_material_requests WHERE project_id=:p AND user_id=:u
            AND activity=:a AND idempotency_key=:key FOR UPDATE''',p=project_id,u=user_id,a=activity,key=key).mappings().first()
        if existing:
            if existing['request_hash']!=request_hash:raise HTTPException(409,'Request key already used with different settings')
            if existing['status']=='completed':return existing['result_reference']
            if existing['status'] in ('pending','running'):raise HTTPException(409,'This study request is still in progress')
            raise HTTPException(409,'This study request failed. Start a new request to try again.')
        request_id=str(uuid.uuid4())
        inv.execute(db,'''INSERT INTO study_material_requests(id,user_id,project_id,activity,pool_id,idempotency_key,
            request_hash,scope_snapshot,requested_count,status,lease_until)
            VALUES (:id,:u,:p,:a,:pool,:key,:hash,CAST(:spec AS jsonb),:n,'running',now()+interval '3 minutes')''',id=request_id,u=user_id,p=project_id,a=activity,pool=pool['id'],key=key,hash=request_hash,spec=json.dumps(spec),n=count)
        job=dict(inv.execute(db,'''INSERT INTO study_generation_jobs(pool_id,kind,request_id,priority,status,preferences_revision,
            lease_until,fencing_token) VALUES (:pool,'on_demand',:r,100,'running',1,now()+interval '3 minutes',1) RETURNING *''',pool=pool['id'],r=request_id).mappings().one())
        db.commit()
    try:
        async with heartbeat(sessions,job,request_id):
            scope=resolve_scope(project_id,topic_ids,limit=80,balance_topics=True)
            with sessions() as db:
                inv.lock_pool(db,pool['id']);inv.check_job(db,job)
                slots=inv.plan(db,pool,scope['topics'],count,served=True)
                if len(slots)!=count:raise HTTPException(422,'Not enough usable study material in the selected categories')
                picked,missing=inv.reserve(db,pool,request_id,slots)
                snapshot=inv.source_snapshot(db,project_id,[c['chunk_id'] for c in scope['chunks']])
                if missing:inv.add_slots(db,job,pool,missing)
                db.commit()
            if missing:
                # Preserve desired topic/style, but generation service indexes slots from zero.
                generation_slots=[dict(s,slot=i) for i,s in enumerate(missing)]
                generated=await generate(dict(pool,_on_demand=True),generation_slots,scope)
                for slot,item in zip(missing,generated):
                    slot['topic_id']=item['topic_id']
                    slot['topic']=item['topic']
                with sessions() as db:
                    inv.lock_pool(db,pool['id']);inv.check_job(db,job)
                    inv.store_items(db,pool,generated,snapshot,job)
                    # Publishing to inventory first retains validated material if final assembly fails.
                    inv.execute(db,"UPDATE study_generation_job_slots SET state='completed' WHERE job_id=:id",id=job['id'])
                    db.commit()
                with sessions() as db:
                    inv.lock_pool(db,pool['id']);inv.check_job(db,job)
                    more,missing=inv.reserve(db,pool,request_id,missing);picked+=more;db.commit()
            if missing:raise HTTPException(503,'Unable to assemble the requested complete activity. No partial activity was saved.')
            with sessions() as db:
                inv.lock_pool(db,pool['id']);inv.check_job(db,job)
                # Source validity and reservation ownership are checked at the final commit boundary.
                item_ids=[str(i['id']) for i in picked]
                valid=inv.execute(db,'''SELECT i.id FROM study_inventory_items i JOIN topics t ON t.id=i.topic_id
                    WHERE i.id=ANY(CAST(:ids AS uuid[])) AND i.state='reserved' AND i.reservation_request_id=:r
                    AND (t.module_id IS NULL OR EXISTS(SELECT 1 FROM study_modules m WHERE m.id=t.module_id AND m.accepted_for_study))
                    FOR UPDATE OF i''',ids=item_ids,r=request_id).fetchall()
                if len(valid)!=len(picked):raise HTTPException(409,'Study material changed while preparing this activity')
                evidence=inv.execute(db,'''SELECT item_id,chunk_id,source_revision FROM study_inventory_item_sources
                    WHERE item_id=ANY(CAST(:ids AS uuid[]))''',ids=item_ids).fetchall()
                fresh=inv.source_snapshot(db,project_id,[e[1] for e in evidence],lock=True)
                if len({str(e[0]) for e in evidence})!=len(picked) or any(str(e[1]) not in fresh or fresh[str(e[1])]['revision']!=e[2] for e in evidence):
                    raise HTTPException(409,'Study sources changed while preparing this activity')
                picked.sort(key=lambda i:i['slot'])
                result=publish(db,pool,picked)  # includes unique inventory_item_id links
                for selected in picked:
                    inv.execute(db,"UPDATE study_inventory_items SET state='consumed',consumed_at=now(),reservation_request_id=NULL,reserved_until=NULL WHERE id=:id",id=selected['id'])
                    inv.execute(db,'UPDATE study_inventory_topic_progress SET last_served_at=now() WHERE pool_id=:p AND topic_id=:t',p=pool['id'],t=selected['payload']['topic_id'])
                inv.execute(db,"UPDATE study_material_requests SET status='completed',result_reference=CAST(:result AS jsonb),lease_until=NULL WHERE id=:id",result=json.dumps(result,default=str),id=request_id)
                inv.execute(db,"UPDATE study_generation_jobs SET status='completed',lease_until=NULL WHERE id=:id",id=job['id'])
                inv.enqueue(db,pool['id']);db.commit()
                return result
    except Exception as error:
        with sessions() as db:
            try:
                inv.lock_pool(db,pool['id'])
                inv.execute(db,"UPDATE study_inventory_items SET state='available',reservation_request_id=NULL,reserved_until=NULL WHERE reservation_request_id=:r AND state='reserved'",r=request_id)
                inv.execute(db,"UPDATE study_material_requests SET status='failed',error_code=:e,lease_until=NULL WHERE id=:r AND status='running'",r=request_id,e=type(error).__name__)
                inv.execute(db,"UPDATE study_generation_jobs SET status='failed',error_code=:e,lease_until=NULL WHERE id=:id AND status='running'",id=job['id'],e=type(error).__name__)
                inv.execute(db,"UPDATE study_generation_job_slots SET state='failed' WHERE job_id=:id AND state='running'",id=job['id'])
                db.commit()
            except HTTPException:pass
        raise_if_quota_exhausted(error)
        raise
