"""Bound multi-row insertion; caller owns the transaction and rollback."""
import json
from sqlalchemy import text

FIELDS = ('quiz_id', 'question', 'correct_answer', 'options', 'explanation',
          'explanation_long', 'source_document', 'source_page', 'topic', 'topic_id', 'question_order')


def insert_quiz_questions(db, quiz_id, questions, expected_count):
    if not questions or len(questions) != expected_count:
        raise ValueError('Quiz persistence input count mismatch')
    parameters, values = {}, []
    for index, question in enumerate(questions):
        row = dict(question, quiz_id=quiz_id, question_order=index,
                   options=json.dumps(question['options']))
        values.append('(' + ', '.join(f':{field}_{index}' for field in FIELDS) + ')')
        parameters.update({f'{field}_{index}': row.get(field) for field in FIELDS})
    # Only constant column names and generated parameter names enter SQL.
    rows = db.execute(text('INSERT INTO quiz_questions (' + ', '.join(FIELDS)
        + ') VALUES ' + ', '.join(values) + ' RETURNING id, question_order'), parameters).fetchall()
    mapping = {}
    ids = set()
    for identifier, order in rows:
        if (identifier is None or type(order) is not int or order not in range(expected_count)
                or order in mapping or str(identifier) in ids):
            raise ValueError('Invalid quiz question ID/order mapping')
        mapping[order] = str(identifier)
        ids.add(str(identifier))
    if set(mapping) != set(range(expected_count)):
        raise ValueError('Incomplete quiz question ID/order mapping')
    return mapping
