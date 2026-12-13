import unittest
from oral_evaluation import normalize_oral_response, oral_prompt

class OralEvaluationTests(unittest.TestCase):
    def response(self, **kw):
        data=dict(intent='answer', evaluation='correct', score=1, feedback='Review',
                  wrong_claims=[],unverified_claims=[],missing=[],hint='',explanation='')
        data.update(kw)
        return data

    def test_dialogue_never_grades(self):
        for intent in ('clarification','hint','ambiguous'):
            data=normalize_oral_response(self.response(intent=intent))
            self.assertIsNone(data['evaluation'])
            self.assertIsNone(data['score'])

    def test_detected_numeric_error_cannot_be_approved(self):
        data=normalize_oral_response(self.response(wrong_claims=['60 mmHg is not the normal arterial value.']))
        self.assertEqual(data['evaluation'],'partial')
        self.assertLess(data['score'],1)

    def test_unverified_extra_claim_is_not_endorsed(self):
        data=normalize_oral_response(self.response(unverified_claims=['Value not established by supplied sources']))
        self.assertNotEqual(data['evaluation'],'correct')

    def test_integration_can_be_correct(self):
        self.assertEqual(normalize_oral_response(self.response(intent='integration'))['evaluation'],'correct')

    def test_bad_output_does_not_invent_negative_grade(self):
        for data in ({}, self.response(score=True), self.response(score=2), self.response(wrong_claims='error')):
            with self.assertRaises(ValueError): normalize_oral_response(data)

    def test_prompt_contains_current_dialogue_and_evidence(self):
        prompt=oral_prompt('Q','venous 60',['user: prior answer'],[{'document':'lecture','page':4,'text':'venous 46'}],'Italian')
        for expected in ('venous 60','venous 46','prior answer','Italian','EVERY substantive claim','Tutor explanations are not student knowledge'):
            self.assertIn(expected,prompt)
