"""Prepare validated flashcards without inserting user activities."""
import asyncio
import json
import time
from fastapi import HTTPException
import ai_cost_test as cost
from topic_generation_coverage import load_generation_coverage, plan_topic_slots, missing_topic_groups

async def prepare_flashcards(project_id, req, user, db, *, client, resolve_learning_scope, plan_override=None, language=None, excluded_questions=(), allow_partial=False):
    req = req or {}
    num_cards = 10

    topics_list = []
    topic_ids = []

    if req and isinstance(req, dict):

        num_cards = req.get("num_cards", 10)

        topics_list = req.get("topics", [])
        topic_ids = req.get("topic_ids", [])

        if isinstance(topics_list, str):
            topics_list = [topics_list]

    print(f"🔥 START FLASHCARDS: Project {project_id} | Topics: {topics_list}")
    if type(num_cards) is not int or num_cards < 1:
        raise HTTPException(status_code=422, detail="Choose a positive number of flashcards.")

    # =====================================
    # NEW LEARNING GRAPH RETRIEVAL
    # =====================================
    retrieval_start = time.time()
    scope = resolve_learning_scope(
        project_id=project_id,
        topic_ids=req.get("topic_ids", []),
        limit=30, balance_topics=True
    )

    print("🧠 FLASHCARD LEARNING SCOPE:", scope["scope_type"])

    context_chunks = scope["chunks"]

    print("📦 FLASHCARD CHUNKS:", len(context_chunks))

    if not context_chunks:
        print("❌ NESSUN TESTO TROVATO NEL PROGETTO")
        raise HTTPException(status_code=422, detail="Not enough usable study material in the selected categories. Select more categories or request fewer flashcards.")

    unavailable_topics = set(map(str, topic_ids)) - {str(t['id']) for t in scope['topics']}
    if unavailable_topics:
        print("GENERATION_SKIPPED_TOPICS", json.dumps({"project_id": str(project_id),
            "activity": "flashcards", "topic_ids": sorted(unavailable_topics)}))

    coverage = load_generation_coverage(db, user['id'], project_id,
        [t['id'] for t in scope['topics']], 'flashcards')
    plan = plan_override if plan_override is not None else plan_topic_slots(scope['topics'], num_cards, coverage)
    print("FLASHCARD_TOPIC_PLAN", json.dumps(plan))
    accepted = []
    seen = {" ".join(q.get("question", "").lower().split()) for q in excluded_questions}
    generated_count = 0
    # Bounded source context: at most four topics (32 chunks) per request.
    for attempt in range(3):
        groups = missing_topic_groups(plan, accepted)
        if not groups:
            break
        for offset in range(0, len(groups), 4):
            targets = {g[0]['topic_id']: g for g in groups[offset:offset + 4]}
            pool = [c for c in context_chunks if c['topic_id'] in targets]
            by_ref = {f'CH-{i}': c for i, c in enumerate(pool)}
            material = [{'chunk_id': ref, 'topic_id': c['topic_id'],
                         'topic': c['topic'], 'text': c['chunk_text']}
                        for ref, c in by_ref.items()]
            quotas = [{'topic_id': tid, 'count': len(slots)} for tid, slots in targets.items()]
            prompt = ("Generate academic flashcards using ONLY the supplied material. "
                "Respect every topic quota. Cite the supporting chunk_id for each card. "
                "Each card must test a different concept. Return JSON: "
                '{"flashcards":[{"question":"...","answer":"...","chunk_id":"CH-0"}]}'
                + "\nTOPIC QUOTAS: " + json.dumps(quotas)
                + "\nALREADY ACCEPTED (do not repeat): " + json.dumps([c['question'] for c in list(excluded_questions)+accepted])
                + "\nMATERIAL: " + json.dumps(material, ensure_ascii=False))
            if language:
                prompt += "\nWrite all questions and answers in " + language + "."
            response = await asyncio.to_thread(cost.bind_call(client.chat.completions.create,
                cost_feature="flashcards", cost_suboperation="generation", cost_attempt=attempt + 1),
                model="gpt-4o-mini", temperature=0.4,
                messages=[{"role": "system", "content": "You are an academic tutor. Respond in JSON."},
                          {"role": "user", "content": prompt}], response_format={"type": "json_object"})
            gpt_text = response.choices[0].message.content
            raw_cards = json.loads(gpt_text).get('flashcards', [])
            generated_count += len(raw_cards)
            for card in raw_cards:
                if not isinstance(card, dict):
                    continue
                q = str(card.get('question') or '').strip()
                answer = str(card.get('answer') or '').strip()
                source = by_ref.get(str(card.get('chunk_id', '')))
                key = ' '.join(q.lower().split())
                if not q or not answer or key in seen or source is None:
                    continue
                slots = targets[source['topic_id']]
                if not slots:
                    continue
                slot = slots.pop(0)
                accepted.append(dict(question=q, answer=answer, topic=source['topic'],
                    topic_id=source['topic_id'], _coverage_slot=slot['slot'],
                            source_chunk_ids=[source['chunk_id']],
                            source_document=source.get('doc_title'), source_page=source.get('page')))
                seen.add(key)
    if len(accepted) != num_cards and not (allow_partial and 0 < len(accepted) < num_cards):
        raise HTTPException(status_code=503, detail="Unable to cover the requested topics with enough flashcards. No partial deck was saved.")
    flashcards = sorted(accepted, key=lambda c: c['_coverage_slot'])
    for card in flashcards:
        card.pop('_coverage_slot', None)

    if cost.enabled():
        cost.metrics(requested_count=num_cards, generated_count=generated_count)
    return flashcards
