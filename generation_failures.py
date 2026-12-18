"""Provider failures that retries/refills cannot repair."""
from fastapi import HTTPException

class ProviderQuotaExhausted(HTTPException):
    def __init__(self):
        super().__init__(503, 'Study generation is temporarily unavailable because the AI service has no remaining API credits.')


def raise_if_quota_exhausted(error):
    if isinstance(error, ProviderQuotaExhausted):raise error
    code=getattr(error,'code',None)
    body=getattr(error,'body',None)
    if isinstance(body,dict):
        detail=body.get('error',body)
        if isinstance(detail,dict):
            code=detail.get('code') or detail.get('type') or code
    if code in ('insufficient_quota','credit_balance_exhausted'):
        raise ProviderQuotaExhausted() from error
