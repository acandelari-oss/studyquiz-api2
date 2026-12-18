"""Transactional inventory primitives. No provider calls; caller owns commit/rollback."""
import hashlib
import json
import os
import uuid
from sqlalchemy import text
from fastapi import HTTPException


def enabled():
    return os.environ.get('DOUNO_STUDY_INVENTORY', '0') == '1'


def execute(db, statement, **params):
    return db.execute(text(statement), params)


def owned(db, project_id, user_id):
    row = execute(db, 'SELECT id FROM projects WHERE id=:p AND user_id=:u FOR UPDATE', p=project_id, u=user_id).first()
    if not row:
        raise HTTPException(403, 'Access denied')


def preferences(db, project_id, user_id, values):
    owned(db, project_id, user_id)
    difficulty, style = values.get('quiz_difficulty'), values.get('quiz_style')
    if difficulty not in ('easy','medium','hard') or style not in ('exam','reasoning','balanced'):
        raise HTTPException(422, 'Choose quiz difficulty and style')
    languages = [values.get('quiz_language'), values.get('flashcard_language')]
    from language_registry import LANGUAGE_REGISTRY
    for language in languages:
        if language not in {v['name'] for v in LANGUAGE_REGISTRY.values() if v['enabled']}:
            raise HTTPException(422, 'Unsupported study language')
    row = execute(db, '''INSERT INTO study_material_preferences(user_id,project_id,quiz_difficulty,quiz_style,quiz_language,flashcard_language)
        VALUES (:u,:p,:d,:s,:ql,:fl) ON CONFLICT(user_id,project_id) DO UPDATE SET
        quiz_difficulty=excluded.quiz_difficulty,quiz_style=excluded.quiz_style,
        quiz_language=excluded.quiz_language,flashcard_language=excluded.flashcard_language,
        revision=study_material_preferences.revision + CASE WHEN
        (study_material_preferences.quiz_difficulty,study_material_preferences.quiz_style,study_material_preferences.quiz_language,study_material_preferences.flashcard_language)
        IS DISTINCT FROM (excluded.quiz_difficulty,excluded.quiz_style,excluded.quiz_language,excluded.flashcard_language) THEN 1 ELSE 0 END,
        updated_at=now() RETURNING revision''',u=user_id,p=project_id,d=difficulty,s=style,ql=languages[0],fl=languages[1]).scalar()
    pools=[]
    for activity, language, d, s in [('quiz',languages[0],difficulty,style),('flashcards',languages[1],None,None)]:
        pool = get_pool(db, project_id, user_id, activity, language, d, s, create=True)
        execute(db, '''UPDATE study_inventory_pools SET auto_refill_enabled=false WHERE project_id=:p
            AND activity=:a AND id<>:id''',p=project_id,a=activity,id=pool['id'])
        execute(db, '''UPDATE study_generation_jobs SET status='cancelled',fencing_token=fencing_token+1
            WHERE pool_id IN (SELECT id FROM study_inventory_pools WHERE project_id=:p AND activity=:a AND id<>:id)
            AND kind IN ('initial','refill') AND status IN ('queued','running','retry_wait')''',p=project_id,a=activity,id=pool['id'])
        execute(db, 'UPDATE study_inventory_pools SET auto_refill_enabled=true WHERE id=:id',id=pool['id'])
        # Explicit confirmation also permits resuming after a provider-credit failure.
        execute(db, "UPDATE study_generation_jobs SET error_code=NULL WHERE pool_id=:id AND status='failed'",id=pool['id'])
        enqueue(db, pool['id'], revision=row, resume=True)
        pools.append(pool['id'])
    return pools


def get_pool(db, project_id, user_id, activity, language, difficulty=None, style=None, create=False):
    params=dict(p=project_id,u=user_id,a=activity,l=language,d=difficulty,s=style)
    query='''SELECT * FROM study_inventory_pools WHERE project_id=:p AND user_id=:u AND activity=:a
        AND language=:l AND difficulty IS NOT DISTINCT FROM :d AND style IS NOT DISTINCT FROM :s
        AND compatibility_version=1'''
    row=execute(db, query, **params).mappings().first()
    if not row and create:
        execute(db, '''INSERT INTO study_inventory_pools(project_id,user_id,activity,language,difficulty,style)
            VALUES (:p,:u,:a,:l,:d,:s) ON CONFLICT DO NOTHING''',**params)
        row=execute(db,query,**params).mappings().first()
    return dict(row) if row else None


def lock_pool(db, pool_id):
    row=execute(db,'SELECT * FROM study_inventory_pools WHERE id=:id FOR UPDATE',id=pool_id).mappings().first()
    if not row: raise HTTPException(409,'Study material scope changed')
    return dict(row)


def enqueue(db, pool_id, revision=None, resume=False):
    pool=lock_pool(db,pool_id)
    if not pool['auto_refill_enabled']: return
    count=execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:id AND state='available'",id=pool_id).scalar()
    # Explicit preference confirmation resumes an interrupted fill above 30.
    if resume:
        if count >= pool['target_count']: return
    elif count > pool['low_watermark']:
        return
    if execute(db,"SELECT 1 FROM study_generation_jobs WHERE pool_id=:id AND status='failed' AND error_code IS NOT NULL LIMIT 1",id=pool_id).first(): return
    revision=revision or execute(db,'SELECT revision FROM study_material_preferences WHERE project_id=:p AND user_id=:u',p=pool['project_id'],u=pool['user_id']).scalar()
    execute(db,'''INSERT INTO study_generation_jobs(pool_id,kind,preferences_revision)
        VALUES (:id,'refill',:r) ON CONFLICT DO NOTHING''',id=pool_id,r=revision or 1)


def reclaim(db):
    # Expired HTTP requests release their reservations. A live handler renews its lease.
    expired=execute(db,"SELECT id,pool_id FROM study_material_requests WHERE status='running' AND lease_until<now()").fetchall()
    for request,pool in expired:
        lock_pool(db,pool)
        if not execute(db,"SELECT id FROM study_material_requests WHERE id=:r AND status='running' AND lease_until<now() FOR UPDATE SKIP LOCKED",r=request).first():continue
        execute(db,"UPDATE study_inventory_items SET state='available',reservation_request_id=NULL,reserved_until=NULL WHERE reservation_request_id=:r AND state='reserved'",r=request)
        execute(db,"UPDATE study_material_requests SET status='failed',error_code='lease_expired' WHERE id=:r",r=request)
        execute(db,"UPDATE study_generation_jobs SET status='failed',error_code='lease_expired' WHERE request_id=:r AND status='running'",r=request)
    execute(db,"UPDATE study_generation_job_slots SET state='failed' WHERE state='running' AND job_id IN (SELECT id FROM study_generation_jobs WHERE kind IN ('initial','refill') AND status='running' AND lease_until<now())")
    execute(db,"UPDATE study_generation_jobs SET status='queued',lease_owner=NULL,lease_until=NULL,fencing_token=fencing_token+1 WHERE kind IN ('initial','refill') AND status='running' AND lease_until<now()")


def claim(db, owner):
    reclaim(db)
    row=execute(db,'''SELECT j.id FROM study_generation_jobs j JOIN study_inventory_pools p ON p.id=j.pool_id
      WHERE j.kind IN ('initial','refill') AND j.status IN ('queued','retry_wait') AND j.run_after<=now()
      AND p.auto_refill_enabled AND NOT EXISTS (
        SELECT 1 FROM study_generation_jobs demand JOIN study_inventory_pools dp ON dp.id=demand.pool_id
        WHERE dp.project_id=p.project_id AND demand.kind='on_demand' AND demand.status='running')
      ORDER BY j.priority DESC,j.updated_at,j.id FOR UPDATE OF j SKIP LOCKED LIMIT 1''').first()
    if not row:return None
    job=execute(db,'''UPDATE study_generation_jobs SET status='running',lease_owner=:owner,
      lease_until=now()+interval '3 minutes',fencing_token=fencing_token+1,updated_at=now()
      WHERE id=:id RETURNING *''',owner=owner,id=row[0]).mappings().one()
    return dict(job)


def check_job(db, job):
    row=execute(db,"SELECT * FROM study_generation_jobs WHERE id=:id AND fencing_token=:token AND status='running' AND lease_until>now() FOR UPDATE",id=job['id'],token=job['fencing_token']).first()
    if not row:raise HTTPException(409,'Generation lease expired')


def plan(db, pool, topics, count, served=False):
    """Persistent fair rotation; pool lock serializes planning with publication."""
    lock_pool(db,pool['id'])
    if not topics:return []
    by_id={str(t['id']):t for t in topics}
    existing={str(r[0]) for r in execute(db,'SELECT topic_id FROM study_inventory_topic_progress WHERE pool_id=:id',id=pool['id']).fetchall()}
    new_ids=[t['id'] for t in topics if str(t['id']) not in existing]
    from topic_generation_coverage import load_generation_coverage
    historical=load_generation_coverage(db,pool['user_id'],pool['project_id'],new_ids,pool['activity']) if new_ids else {}
    for topic in topics:
        execute(db,'''INSERT INTO study_inventory_topic_progress(pool_id,project_id,topic_id,tie_break_order,produced_count)
            VALUES (:pool,:p,:t,:order,:produced) ON CONFLICT DO NOTHING''',pool=pool['id'],p=pool['project_id'],t=topic['id'],order=uuid.uuid4().int % (2**62),produced=historical.get(str(topic['id']),{}).get('generated_count',0))
    rows=execute(db,'''SELECT topic_id,produced_count,tie_break_order,last_served_at FROM study_inventory_topic_progress
        WHERE pool_id=:id AND (:served OR retry_after IS NULL OR retry_after<=now())''',id=pool['id'],served=served).mappings().all()
    rows=[dict(r) for r in rows if str(r['topic_id']) in by_id]
    # Production rotation includes pending work, so a second worker/request cannot plan the same deficit.
    pending=execute(db,'''SELECT s.topic_id,count(*) FROM study_generation_job_slots s JOIN study_generation_jobs j ON j.id=s.job_id
        WHERE s.pool_id=:id AND s.state IN ('pending','running') AND j.status IN ('queued','running','retry_wait') GROUP BY s.topic_id''',id=pool['id']).fetchall()
    counts={str(r['topic_id']):r['produced_count'] for r in rows}
    for t,n in pending:counts[str(t)]=counts.get(str(t),0)+n
    result=[]
    for index in range(count):
        if not rows:break
        if served:
            # Oldest served first for consumption; rotate within this request.
            rows.sort(key=lambda r:(r.get('_selected',0),str(r['last_served_at'] or ''),r['tie_break_order']))
        else: rows.sort(key=lambda r:(counts[str(r['topic_id'])],r['tie_break_order']))
        row=rows[0]; tid=str(row['topic_id']);row['_selected']=row.get('_selected',0)+1
        counts[tid]+=1
        style=pool['style']
        if style=='balanced':
            # Continue alternating across background lots, not always from exam.
            offset=sum(r['produced_count'] for r in rows) if not served else 0
            style=('exam' if index%2==0 and index<(count//2)*2 else 'reasoning') if served else ('exam' if (offset+index)%2==0 else 'reasoning')
        result.append(dict(slot=index,topic_id=tid,topic=by_id[tid]['topic'],style=style))
    return result


def add_slots(db,job,pool,slots):
    for slot in slots:
        slot['job_slot_id']=str(uuid.uuid4())
        execute(db,'''INSERT INTO study_generation_job_slots(id,job_id,pool_id,project_id,topic_id,actual_style,state)
            VALUES (:id,:j,:pool,:p,:t,:s,'running')''',id=slot['job_slot_id'],j=job['id'],pool=pool['id'],p=pool['project_id'],t=slot['topic_id'],s=slot['style'])


def source_snapshot(db, project_id, chunk_ids, lock=False):
    if not chunk_ids:return {}
    rows=execute(db,'''SELECT id,document_id,page,md5(chunk_text) AS revision,chunk_text,chunk_role,doc_title FROM chunks
        WHERE project_id=:p AND id=ANY(CAST(:ids AS bigint[]))''' + (' FOR SHARE' if lock else ''),p=project_id,ids=list(map(int,chunk_ids))).mappings().all()
    from chunk_roles import normalize_chunk_role
    result={}
    for r in rows:
        if normalize_chunk_role(r['chunk_role'],r['chunk_text'],page_number=r['page'],doc_title=r['doc_title'])=='teaching':
            result[str(r['id'])]={key:r[key] for key in ('id','document_id','page','revision')}
    return result


def store_items(db,pool,items,snapshot,job=None,slots=()):
    lock_pool(db,pool['id'])
    if job:check_job(db,job)
    ids=[]
    for item in items:
        citations=list(dict.fromkeys(str(i) for i in item.get('source_chunk_ids',[])))
        fresh=source_snapshot(db,pool['project_id'],citations)
        if not citations or any(c not in snapshot or fresh.get(c)!=snapshot[c] for c in citations):
            raise HTTPException(409,'Study source changed during generation')
        topic=execute(db,'''SELECT module_id FROM topics WHERE id=:t AND project_id=:p
            AND (module_id IS NULL OR EXISTS(SELECT 1 FROM study_modules WHERE id=topics.module_id AND accepted_for_study))''',t=item['topic_id'],p=pool['project_id']).first()
        if not topic:raise HTTPException(409,'Topic no longer available for study')
        fingerprint=hashlib.sha256(' '.join(item['question'].casefold().split()).encode()).hexdigest()
        identifier=execute(db,'''INSERT INTO study_inventory_items(pool_id,project_id,topic_id,module_id,actual_style,
            payload,content_fingerprint,source_revision,generator_version,validator_version,job_id)
            VALUES (:pool,:p,:t,:m,:style,CAST(:payload AS jsonb),:fp,:revision,'shared-v1','shared-v1',:job)
            ON CONFLICT(pool_id,content_fingerprint) DO NOTHING RETURNING id''',pool=pool['id'],p=pool['project_id'],t=item['topic_id'],m=topic[0],style=item.get('actual_style'),payload=json.dumps(item),fp=fingerprint,revision=json.dumps({c:snapshot[c]['revision'] for c in citations}),job=job['id'] if job else None).scalar()
        if not identifier:continue
        for c in citations:
            source=snapshot[c]
            execute(db,'''INSERT INTO study_inventory_item_sources(item_id,project_id,chunk_id,document_id,source_revision,page)
              VALUES (:i,:p,:c,:d,:r,:page)''',i=identifier,p=pool['project_id'],c=int(c),d=source['document_id'],r=source['revision'],page=source['page'])
        execute(db,'UPDATE study_inventory_topic_progress SET produced_count=produced_count+1,consecutive_failures=0,retry_after=NULL WHERE pool_id=:pool AND topic_id=:t',pool=pool['id'],t=item['topic_id'])
        ids.append(identifier)
    return ids


def notify_ready(db,pool):
    count=execute(db,"SELECT count(*) FROM study_inventory_items WHERE pool_id=:id AND state='available'",id=pool['id']).scalar()
    if count>=30:
        execute(db,'''INSERT INTO study_material_notifications(user_id,project_id,pool_id,activity,event_type,event_key)
            VALUES (:u,:p,:id,:a,'first_30',:key) ON CONFLICT DO NOTHING''',u=pool['user_id'],p=pool['project_id'],id=pool['id'],a=pool['activity'],key=str(pool['user_id'])+':'+str(pool['project_id'])+':first_30')
        execute(db,'UPDATE study_inventory_pools SET readiness_notified_at=coalesce(readiness_notified_at,now()) WHERE id=:id',id=pool['id'])


def reserve(db,pool,request_id,slots):
    lock_pool(db,pool['id']);picked=[];missing=[]
    for slot in slots:
        row=execute(db,'''SELECT id,payload FROM study_inventory_items WHERE pool_id=:pool AND state='available'
            AND topic_id=:t AND actual_style IS NOT DISTINCT FROM :s ORDER BY created_at,id FOR UPDATE SKIP LOCKED LIMIT 1''',pool=pool['id'],t=slot['topic_id'],s=slot['style']).mappings().first()
        if row:
            execute(db,"UPDATE study_inventory_items SET state='reserved',reservation_request_id=:r,reserved_until=now()+interval '3 minutes' WHERE id=:i",r=request_id,i=row['id'])
            picked.append(dict(slot=slot['slot'],id=row['id'],payload=row['payload']))
        else:missing.append(slot)
    return picked,missing
