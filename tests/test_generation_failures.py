import unittest
from types import SimpleNamespace
from generation_failures import raise_if_quota_exhausted, ProviderQuotaExhausted

class QuotaTests(unittest.TestCase):
    def test_exhausted_credits_are_not_a_quality_retry(self):
        for body in ({'code':'credit_balance_exhausted'}, {'error':{'type':'insufficient_quota'}}):
            error=RuntimeError('provider');error.body=body
            with self.assertRaises(ProviderQuotaExhausted):raise_if_quota_exhausted(error)
    def test_transient_rate_limits_are_not_treated_as_missing_credits(self):
        error=RuntimeError('rate limit');error.code='rate_limit_exceeded'
        self.assertIsNone(raise_if_quota_exhausted(error))
