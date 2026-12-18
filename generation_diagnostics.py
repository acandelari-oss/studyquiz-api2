"""Correlated failure locations, without provider bodies, SQL parameters or secrets."""
import json
from pathlib import Path
import traceback


def log_quiz_preparation_failure(error, project_id, generation_id):
    frames = traceback.extract_tb(error.__traceback__)
    record = {
        'project_id': str(project_id),
        'generation_id': str(generation_id),
        'exception_type': type(error).__name__,
        'frames': [{'file': Path(frame.filename).name, 'line': frame.lineno,
                    'function': frame.name} for frame in frames[-8:]],
    }
    # Provider error messages can include request content; only expose stable codes.
    status = getattr(error, 'status_code', None)
    if type(status) is int:
        record['status_code'] = status
    print('QUIZ_PREPARATION_ERROR', json.dumps(record, sort_keys=True))


def log_inventory_failure(error, job, attempts, permanent, activity=None):
    """One compact line; never include arbitrary provider messages or payloads."""
    frames = traceback.extract_tb(error.__traceback__)
    record = {
        'job_id': str(job['id']), 'pool_id': str(job['pool_id']),
        'exception_type': type(error).__name__, 'attempt': attempts, 'activity': activity,
        'status': 'failed' if permanent else 'retry_wait',
        'status_code': getattr(error, 'status_code', None),
        'frames': [{'file': Path(f.filename).name, 'line': f.lineno,
                    'function': f.name} for f in frames[-3:]],
    }
    print('STUDY_INVENTORY_FAILURE_DETAILS', json.dumps(record, sort_keys=True))
