import unittest
from document_suitability import assess_document_suitability
from taxonomy_document_state import aggregate_status

class SuitabilityTests(unittest.TestCase):
    chunks=[{'chunk_id':1,'page':1,'text':'Who are we and what do we do?'},
            {'chunk_id':2,'page':2,'text':'How would you describe your entrepreneurial personality?'}]
    def result(self, **kw):
        data=dict(decision='insufficient',reason='speaker_dependent',confidence=.99,
                  evidence=[{'chunk_id':str(c['chunk_id']),'quote':c['text']} for c in self.chunks])
        data.update(kw);return data
    def test_supported_rejection(self):
        self.assertEqual(assess_document_suitability(self.chunks,lambda p:self.result())['decision'],'insufficient')
    def test_uncertainty_never_rejects(self):
        for data in (self.result(confidence=.8),self.result(evidence=[]),self.result(reason='short'),{},self.result(decision='sufficient')):
            self.assertNotEqual(assess_document_suitability(self.chunks,lambda p:data)['decision'],'insufficient')
    def test_incomplete_or_failed_review_never_rejects(self):
        def request(p): raise RuntimeError('unavailable')
        for chunks in ([], self.chunks, [{'chunk_id':1,'text':'a'*60001}]):
            self.assertEqual(assess_document_suitability(chunks,request)['decision'],'uncertain')
    def test_ignored_document_does_not_block_siblings(self):
        self.assertEqual(aggregate_status(['ignored','ready']),'ready')
        self.assertEqual(aggregate_status(['ignored','building']),'building')
        self.assertEqual(aggregate_status(['ignored','failed']),'failed')
