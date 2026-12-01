import unittest
from quiz_options import resolve_correct_answer


class AnswerResolutionTests(unittest.TestCase):
    def test_explicit_keys(self):
        for value in (1, '1', 'B', 'second', ' second '):
            with self.subTest(value=value):
                self.assertEqual(resolve_correct_answer({'options': ['first', 'second'], 'correct': value}), 1)

    def test_bad_keys_never_default_to_zero(self):
        for value in ('tempesità', 'sec', '', True, 1.5, -1, 5, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    resolve_correct_answer({'options': ['first', 'second'], 'correct': value})

    def test_ambiguity_and_conflicts(self):
        for question in (
            {'options': ['same', 'same'], 'correct': 'same'},
            {'options': ['first', 'second'], 'correct': 0, 'correct_answer': 1},
            {'options': ['first', 'second'], 'correct': 1, 'answer': 'typo'},
        ):
            with self.assertRaises(ValueError):
                resolve_correct_answer(question)

    def test_consistent_aliases_and_numeric_option_text(self):
        self.assertEqual(resolve_correct_answer({'options': ['first', 'second'], 'correct': 1, 'correct_answer': 'second'}), 1)
        self.assertEqual(resolve_correct_answer({'options': ['10', '20'], 'correct': '20'}), 1)
