"""Bound embedding requests without changing source text or chunk order."""
import math


def embedding_batches(chunks, max_items=32, max_bytes=24000):
    batch, size, start = [], 0, 0
    for index, chunk in enumerate(chunks):
        chunk_size = len(chunk.encode('utf-8'))
        if batch and (len(batch) >= max_items or size + chunk_size > max_bytes):
            yield start, batch
            batch, size = [], 0
        if not batch:
            start = index
        batch.append(chunk)
        size += chunk_size
    if batch:
        yield start, batch


def ordered_embeddings(response, count):
    """Use explicit response indices, never provider return order."""
    found = {}
    dimensions = None
    for item in response.data:
        index, vector = item.index, item.embedding
        if type(index) is not int or not 0 <= index < count or index in found:
            raise ValueError('Invalid ingestion embedding index')
        if not vector or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
            raise ValueError('Invalid ingestion embedding vector')
        if dimensions is not None and len(vector) != dimensions:
            raise ValueError('Inconsistent ingestion embedding dimensions')
        dimensions = len(vector)
        found[index] = vector
    if len(found) != count:
        raise ValueError('Incomplete ingestion embedding response')
    return [found[index] for index in range(count)]
