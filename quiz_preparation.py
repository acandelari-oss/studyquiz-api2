"""Final preparation shared by immediate generation and future inventory workers."""
from copy import deepcopy
from quiz_options import resolve_correct_answer, shuffle_question_options


async def prepare_quiz_questions(questions, expected_count, repair_explanation):
    if len(questions) != expected_count or expected_count < 1:
        raise ValueError('Quiz preparation count mismatch')
    # Do not mutate accepted candidates if preparation fails partway through.
    prepared = deepcopy(questions)
    for question in prepared:
        if not isinstance(question.get('question'), str) or not question['question'].strip():
            raise ValueError('Accepted quiz question is missing question text')
        question['correct_answer'] = resolve_correct_answer(question)
        candidates = [question.get(key) for key in ('explanation', 'explanation_long', 'reasoning', 'rationale')]
        explanation = next((v for v in candidates if isinstance(v, str) and v.strip()), '')
        if not explanation:
            explanation = await repair_explanation(question)
        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError('Accepted quiz question is missing explanation')
        question['explanation'] = explanation
        shuffle_question_options(question)
        # Evidence refers to the same correct option after display randomization.
        reasoning = question.get('reasoning')
        if isinstance(reasoning, dict) and 'conclusion_index' in reasoning:
            reasoning['conclusion_index'] = question['correct_answer']
        question.pop('_coverage_slot', None)
    return prepared
