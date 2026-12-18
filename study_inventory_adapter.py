"""Adapter to the existing shared generators and activity tables."""
import uuid
from types import SimpleNamespace
from sqlalchemy import text
from quiz_generation_service import prepare_quiz
from flashcard_generation_service import prepare_flashcards
from quiz_persistence import insert_quiz_questions
from study_inventory_requests import clean_payload


def generator(sessions, client, dependencies_factory):
    async def generate(pool,slots,scope):
        targets={s['topic_id'] for s in slots}
        local_scope=dict(scope,topics=[t for t in scope['topics'] if str(t['id']) in targets],
            chunks=[c for c in scope['chunks'] if str(c['topic_id']) in targets])
        if pool.get('_on_demand'):
            local_scope=scope  # Fallback may use other eligible topics, only within the user's selection.
        local_scope['chunk_count']=len(local_scope['chunks'])
        resolve=lambda *args,**kwargs:local_scope
        with sessions() as db:
            # Include unused stock, not only published activities; bound prompt size.
            excluded=[{'question':r[0]} for r in db.execute(text('''SELECT i.payload->>'question'
                FROM study_inventory_items i JOIN study_inventory_pools p ON p.id=i.pool_id
                WHERE p.project_id=:project AND p.user_id=:user AND p.activity=:activity
                AND i.topic_id=ANY(CAST(:topics AS uuid[])) ORDER BY i.created_at DESC LIMIT 200'''),
                dict(project=pool['project_id'],user=pool['user_id'],activity=pool['activity'],topics=list(targets))).fetchall()]
            if pool['activity']=='quiz':
                values=dict(num_questions=len(slots),difficulty=pool['difficulty'],language=pool['language'],question_style=pool['style'],topic_ids=list(targets),topics=[])
                req=SimpleNamespace(**values);req.dict=lambda:values
                result=await prepare_quiz(str(pool['project_id']),req,{'id':str(pool['user_id'])},db,
                    dependencies_factory(resolve),str(uuid.uuid4()),plan_override=slots,excluded_questions=excluded,allow_reassignment=bool(pool.get('_on_demand')),allow_partial=not bool(pool.get('_on_demand')))
                return result.questions
            return await prepare_flashcards(str(pool['project_id']),{'num_cards':len(slots),'topic_ids':list(targets)},
                {'id':str(pool['user_id'])},db,client=client,resolve_learning_scope=resolve,plan_override=slots,language=pool['language'],excluded_questions=excluded,allow_partial=not bool(pool.get('_on_demand')))
    return generate


def publish(db,pool,picked):
    items=[dict(p['payload']) for p in picked]
    if pool['activity']=='quiz':
        quiz_id=str(uuid.uuid4())
        db.execute(text('''INSERT INTO quizzes(id,project_id,user_id,created_at,num_questions,difficulty,question_style)
            VALUES (:id,:p,:u,now(),:n,:d,:s)'''),dict(id=quiz_id,p=pool['project_id'],u=pool['user_id'],n=len(items),d=pool['difficulty'],s=pool['style']))
        mapping=insert_quiz_questions(db,quiz_id,items,len(items))
        for index,(item,selected) in enumerate(zip(items,picked)):
            db.execute(text('UPDATE quiz_questions SET inventory_item_id=:i WHERE id=:q'),dict(i=selected['id'],q=mapping[index]))
            item['id']=mapping[index];item['quiz_id']=quiz_id
        return {'quiz_id':quiz_id,'questions':[clean_payload(q) for q in items]}
    for item,selected in zip(items,picked):
        identifier=db.execute(text('''INSERT INTO flashcards(project_id,user_id,question,answer,topic,topic_id,inventory_item_id)
            VALUES (:p,:u,:q,:a,:t,:tid,:i) RETURNING id'''),dict(p=pool['project_id'],u=pool['user_id'],q=item['question'],a=item['answer'],t=item['topic'],tid=item['topic_id'],i=selected['id'])).scalar()
        item['id']=str(identifier)
    return {'flashcards':[clean_payload(q) for q in items]}
