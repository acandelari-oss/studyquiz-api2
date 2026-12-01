"""Randomize display positions once, immediately before quiz persistence."""
import random


def shuffle_question_options(question):
    options = question.get("options")
    correct_index = question.get("correct_answer")
    if not isinstance(options, list) or not options:
        raise ValueError("Question must have answer options")
    if type(correct_index) is not int or not 0 <= correct_index < len(options):
        raise ValueError("Question must have a valid normalized correct-answer index")

    # Track original indices rather than matching text, including duplicate labels.
    order = list(range(len(options)))
    random.shuffle(order)
    question["options"] = [options[index] for index in order]
    question["correct_answer"] = order.index(correct_index)
    if "correct" in question:
        question["correct"] = question["correct_answer"]
    if type(question.get("answer")) is int:
        question["answer"] = question["correct_answer"]


def resolve_correct_answer(question):
    """Resolve explicit keys only; never guess from prefixes or edit distance."""
    options = question.get("options")
    if not isinstance(options, list) or not options:
        raise ValueError("invalid_answer_options")
    indices = []
    for field in ("correct_answer", "correct", "answer"):
        value = question.get(field)
        if value is None:
            continue
        if type(value) is int:
            index = value
        elif isinstance(value, str) and value.strip():
            value = value.strip()
            matches = [i for i, option in enumerate(options)
                       if isinstance(option, str) and option.strip() == value]
            if len(matches) == 1:
                index = matches[0]
            elif matches:
                raise ValueError("ambiguous_correct_answer")
            elif value.isascii() and value.isdigit():
                index = int(value)
            elif len(value) == 1 and value.upper() in "ABCDE":
                index = ord(value.upper()) - ord("A")
            else:
                raise ValueError("unresolved_correct_answer")
        else:
            raise ValueError("invalid_correct_answer")
        if not 0 <= index < len(options):
            raise ValueError("correct_answer_out_of_range")
        indices.append(index)
    if not indices:
        raise ValueError("missing_correct_answer")
    if len(set(indices)) != 1:
        raise ValueError("conflicting_correct_answers")
    return indices[0]
