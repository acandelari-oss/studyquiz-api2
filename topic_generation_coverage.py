"""Identity and aggregate coverage of saved material, not student answers."""
from sqlalchemy import bindparam, text
import random
from collections import defaultdict


def plan_topic_slots(topics, count, coverage, style=None):
    """One turn per eligible topic, least-used first; random ties avoid ID bias."""
    ordered = list({str(t['id']): t for t in topics}.values())
    random.shuffle(ordered)
    ordered.sort(key=lambda t: coverage.get(str(t['id']), {}).get('generated_count', 0))
    if not ordered or count < 1:
        return []
    return [dict(slot=i, topic_id=str(ordered[i % len(ordered)]['id']),
                 topic=ordered[i % len(ordered)]['topic'],
                 style=('exam' if i % 2 == 0 and i < (count // 2) * 2 else 'reasoning')
                 if style == 'balanced' else style)
            for i in range(count)]


def missing_topic_groups(plan, accepted, max_group_size=None):
    filled = {q.get('_coverage_slot') for q in accepted}
    groups = defaultdict(list)
    for slot in plan:
        if slot['slot'] not in filled:
            groups[(slot['topic_id'], slot['style'])].append(slot)
    result = list(groups.values())
    if max_group_size:
        return [group[i:i + max_group_size] for group in result
                for i in range(0, len(group), max_group_size)]
    return result


def source_topic_id(question, chunks):
    """Never infer identity from a model-supplied ID or an ambiguous title."""
    citations = question.get('source_chunk_ids') or []
    if not isinstance(citations, list):
        return None
    cited = {str(value) for value in citations}
    identities = {
        str(chunk['topic_id']) for chunk in chunks
        if str(chunk['chunk_id']) in cited
        and chunk.get('topic') == question.get('topic')
        and chunk.get('topic_id')
    }
    return next(iter(identities)) if len(identities) == 1 else None


def load_generation_coverage(db, user_id, project_id, topic_ids, activity):
    """Return only scoped, identified saved items; missing entries have zero use.

    Caller must authorize the project. Quiz and flashcard histories stay separate.
    No material text or student answers are loaded.
    """
    if activity not in {'quiz', 'flashcards'}:
        raise ValueError('Unknown coverage activity')
    if not topic_ids:
        return {}
    if activity == 'quiz':
        query = '''SELECT qq.topic_id, count(*), max(q.created_at)
            FROM quiz_questions qq JOIN quizzes q ON q.id = qq.quiz_id
            JOIN topics t ON t.id = qq.topic_id AND t.project_id = q.project_id
            WHERE q.user_id = :user_id AND q.project_id = :project_id
              AND qq.topic_id IN :topic_ids GROUP BY qq.topic_id'''
    else:
        query = '''SELECT f.topic_id, count(*), max(f.created_at)
            FROM flashcards f
            JOIN topics t ON t.id = f.topic_id AND t.project_id = f.project_id
            WHERE f.user_id = :user_id AND f.project_id = :project_id
              AND f.topic_id IN :topic_ids GROUP BY f.topic_id'''
    rows = db.execute(text(query).bindparams(bindparam('topic_ids', expanding=True)),
                      {'user_id': user_id, 'project_id': project_id,
                       'topic_ids': list(dict.fromkeys(topic_ids))}).fetchall()
    return {str(row[0]): {'generated_count': row[1], 'last_generated_at': row[2]}
            for row in rows}
