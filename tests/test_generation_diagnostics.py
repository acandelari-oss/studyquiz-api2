import json
import unittest
from unittest.mock import patch
from generation_diagnostics import log_quiz_preparation_failure


class GenerationDiagnosticsTests(unittest.TestCase):
    def test_failure_is_correlated_and_located_without_sensitive_message(self):
        try:
            raise RuntimeError('secret token and private request content')
        except RuntimeError as error:
            with patch('builtins.print') as output:
                log_quiz_preparation_failure(error, 'project', 'attempt')
        marker, payload = output.call_args.args
        record = json.loads(payload)
        self.assertEqual(marker, 'QUIZ_PREPARATION_ERROR')
        self.assertEqual(record['exception_type'], 'RuntimeError')
        self.assertEqual(record['generation_id'], 'attempt')
        self.assertEqual(record['frames'][-1]['file'], 'test_generation_diagnostics.py')
        self.assertNotIn('secret', payload)
        self.assertNotIn('private request', payload)


    def test_inventory_failure_is_compact_and_private(self):
        from generation_diagnostics import log_inventory_failure
        from fastapi import HTTPException
        with patch('builtins.print') as output:
            log_inventory_failure(HTTPException(503, 'secret provider body'),
                                  {'id': 'job', 'pool_id': 'pool'}, 3, True, 'quiz')
        marker, payload = output.call_args.args
        record = json.loads(payload)
        self.assertEqual(marker, 'STUDY_INVENTORY_FAILURE_DETAILS')
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(record['status_code'], 503)
        self.assertEqual(record['activity'], 'quiz')
        self.assertNotIn('secret', payload)
