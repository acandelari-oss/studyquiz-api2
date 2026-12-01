import unittest
from types import SimpleNamespace as NS
from ingestion_embeddings import embedding_batches, ordered_embeddings


def response(rows):
    return NS(data=[NS(index=i, embedding=v) for i, v in rows])


class IngestionEmbeddingTests(unittest.TestCase):
    def test_batch_boundaries_preserve_text_and_absolute_indices(self):
        chunks = [f'{i}: è α\n' for i in range(114)]
        batches = list(embedding_batches(chunks))
        self.assertEqual(len(batches), 4)
        self.assertEqual([x for _, batch in batches for x in batch], chunks)
        for start, batch in batches:
            self.assertEqual(batch, chunks[start:start+len(batch)])
            self.assertLessEqual(len(batch), 32)

    def test_byte_budget_and_large_single_input_preserve_content(self):
        chunks = ['è'*6000, 'α'*6001, 'x'*25000, 'last']
        batches = list(embedding_batches(chunks))
        self.assertEqual([len(b) for _, b in batches], [1, 1, 1, 1])
        self.assertEqual([x for _, b in batches for x in b], chunks)
        self.assertEqual(list(embedding_batches([])), [])

    def test_shuffled_results_are_associated_by_index(self):
        self.assertEqual(ordered_embeddings(response([(2,[3.,4.]),(0,[1.,2.]),(1,[2.,3.])]),3),
                         [[1.,2.],[2.,3.],[3.,4.]])

    def test_missing_duplicate_and_invalid_results_fail(self):
        for rows in ([(0,[1.])], [(0,[1.]),(0,[2.])], [(0,[1.]),(2,[2.])],
                     [(0,[1.]),(True,[2.])], [(0,[]),(1,[2.])],
                     [(0,[float('nan')]),(1,[2.])], [(0,[1.]),(1,[2.,3.])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                ordered_embeddings(response(rows),2)

    def test_batch_offsets_keep_metadata_aligned(self):
        chunks = ['text'+str(i) for i in range(70)]
        metadata = [{'page': i//3, 'role': 'teaching' if i%2 else 'exercise', 'provenance': i} for i in range(70)]
        saved = []
        for start, batch in embedding_batches(chunks):
            vectors = ordered_embeddings(response([(i,[float(start+i)]) for i in reversed(range(len(batch)))]),len(batch))
            for offset, (chunk, vector) in enumerate(zip(batch,vectors)):
                saved.append((chunk,vector,metadata[start+offset]))
        self.assertEqual(saved, [(chunk,[float(i)],metadata[i]) for i,chunk in enumerate(chunks)])
