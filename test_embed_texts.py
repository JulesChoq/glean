import sys

import numpy as np

import rag_core


query = " ".join(sys.argv[1:]).strip() or "How do I reset my password?"
chunks, sources = rag_core._load_and_chunk_faqs("faqs")
embeddings = rag_core._embed_texts(chunks)
query_embedding = rag_core._embed_query(query)

assert embeddings.shape[0] == len(chunks)
assert embeddings.shape[1] > 0
assert embeddings.dtype == np.float32
assert np.isfinite(embeddings).all()
assert len(chunks) == len(sources)
assert query_embedding.shape == (embeddings.shape[1],)
assert query_embedding.dtype == np.float32
assert np.isfinite(query_embedding).all()
assert np.isclose(np.linalg.norm(query_embedding), 1.0)
assert np.allclose(
    np.linalg.norm(rag_core._CHUNK_EMBEDS, axis=1),
    np.ones(len(rag_core._CHUNKS)),
)

print("Embedding shape:", embeddings.shape)
print("Embedding dtype:", embeddings.dtype)
print(f"Embedded {len(chunks)} chunks from {len(set(sources))} FAQ files.")
print("Query embedding shape:", query_embedding.shape)
print("Query:", query)
print("Query vector preview:", query_embedding[:10])

for index, (source, vector) in enumerate(zip(sources, embeddings), start=1):
    print(f"FAQ vector {index} ({source}) preview:", vector[:10])
